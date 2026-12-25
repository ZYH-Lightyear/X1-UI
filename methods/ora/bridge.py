"""X1 -> Ora v6 -> KSystem request preview. Zero motion transport or YAM hardware."""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections.abc import Mapping, Sequence
import io
import json
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.request
import uuid

import numpy as np
from PIL import Image, ImageOps
import websockets

from methods.ora._upstream import ensure_ora_importable, resolve_ora_frames_path
from x1_core.kinematics.grippers import GripperMapper
from x1_core.kinematics.transforms import (
    FrameMapper,
    matrix_to_pose,
    matrix_to_pose9,
    pose_to_matrix,
)
from x1_core.profile import RobotProfile, load_profile
from x1_core.services import load_services_config
from x1_core.trajectory.planner import build_dual_trajectory_preview

ensure_ora_importable()
from ora.playground.presets import JPEG_QUALITY, PRESETS  # noqa: E402
from ora.robot.controllers import EefPoseController  # noqa: E402
from ora.robot.protocol import (  # noqa: E402
    encode_jpeg_rgb,
    make_message,
    pack_message,
    unpack_message,
)


DEFAULT_ROBOT_PROFILE_ID = "x1_106_v2"
SPACE = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
CAMERAS = ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]
SHAPES = [[540, 960, 3], [360, 640, 3], [360, 640, 3]]
EGO_CROP_BOX = (160, 180, 1120, 720)
SIDES = ("left", "right")
KEYS = ("ego", "left", "right")


def _coerce_profile(profile: RobotProfile | str | Path | None = None) -> RobotProfile:
    if isinstance(profile, RobotProfile):
        return profile
    return load_profile(DEFAULT_ROBOT_PROFILE_ID if profile is None else profile)


def load_sample(
    folder: str | Path,
    *,
    profile: RobotProfile | str | Path | None = None,
) -> tuple[dict[str, Any], list[bytes], dict[str, Any]]:
    """Load an offline matched observation + telemetry sample bundle from ``folder``."""
    prof = _coerce_profile(profile)
    root = Path(folder).expanduser().resolve()
    meta = json.loads((root / "observation.json").read_text(encoding="utf-8"))["x1_metadata"]
    samples = json.loads((root / "samples.json").read_text(encoding="utf-8"))
    match = next(
        s
        for s in samples
        if s["boot"] == meta["server_boot_id"]
        and s["machine"] == prof.machine_id
        and str(s["info"]["sensor_sequence"]) == str(meta["sensor_sequence"])
    )
    return (
        match["info"],
        [(root / (k + ".jpg")).read_bytes() for k in KEYS],
        meta,
    )


def read_live(
    client_url: str | None = None,
    *,
    profile: RobotProfile | str | Path | None = None,
) -> tuple[dict[str, Any], list[bytes], dict[str, Any]]:
    """Read a matched observation + diagnostics sample from the local X1 Robot Client."""
    prof = _coerce_profile(profile)
    base_url = (client_url or load_services_config().roboapi_client_url).rstrip("/")
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(route: str) -> dict[str, Any]:
        with client.open(f"{base_url}/v1/{route}", timeout=3.0) as resp:
            return json.load(resp)

    for _ in range(10):
        try:
            obs = get("observation")
            diag = get("diagnostics")
        except urllib.error.HTTPError as exc:
            if exc.code != 409:
                raise
            time.sleep(0.15)
            continue
        meta = obs["x1_metadata"]
        info = diag["robot_info"]
        if (
            diag["adapter"]["machine_id"] == prof.machine_id
            and diag["server_boot_id"] == meta["server_boot_id"]
            and info["sensor_sequence"] == meta["sensor_sequence"]
            and not info["sensor_stale"]
        ):
            images = [
                base64.b64decode(obs["camera_" + k].split(",")[-1], validate=True)
                for k in KEYS
            ]
            return info, images, meta
    raise RuntimeError("No matched X1 frame. Check camera freshness and telemetry.")


def station_images(raw: Sequence[bytes]) -> list[np.ndarray]:
    """Fit incoming RGB JPEGs to 1280x720 and crop ego `(160, 180, 1120, 720)` / resize wrists `640x360`."""
    result: list[np.ndarray] = []
    for index, data in enumerate(raw):
        im = Image.open(io.BytesIO(data)).convert("RGB")
        rgb = ImageOps.fit(im, (1280, 720), method=Image.Resampling.LANCZOS)
        rgb = (
            rgb.crop(EGO_CROP_BOX)
            if index == 0
            else rgb.resize((640, 360), Image.Resampling.BOX)
        )
        result.append(np.asarray(rgb))
    return result


def model_images(raw: Sequence[bytes]) -> list[bytes]:
    """Encode ``station_images`` as quality-85 JPEGs matching Ora's ``real`` preset."""
    return [encode_jpeg_rgb(image, quality=JPEG_QUALITY) for image in station_images(raw)]


class Anchor:
    """``T_world_grasp = T_world_base @ T_base_ee @ T_ee_grasp``. Units m, xyzw; closure = 1 - opening."""

    def __init__(
        self,
        info: Mapping[str, Any],
        frames: Mapping[str, Any],
        *,
        profile: RobotProfile | str | Path | None = None,
    ) -> None:
        self.profile = _coerce_profile(profile)
        self.info = info
        self.world = pose_to_matrix(frames["world_from_base"])
        self.tools = [pose_to_matrix(frames["ee_from_grasp"][s]) for s in SIDES]
        self.poses: list[np.ndarray] = []
        row: list[float] = []
        for j, side in enumerate(SIDES):
            arm_info = info["arms"][j]
            t = self.world @ pose_to_matrix(arm_info["ee_xquat_in_base"]) @ self.tools[j]
            self.poses.append(t)
            opening = GripperMapper(self.profile.grippers[side]).observe(arm_info["gripper_angle"])
            row.extend([*matrix_to_pose9(t), 1.0 - opening])
        self.state = np.asarray(row, dtype=np.float32)

    def arrays(self, actions: Any) -> dict[str, list[list[float]]]:
        values = np.asarray(actions, dtype=float)
        if values.shape != (5, 20) or not np.isfinite(values).all():
            raise ValueError("Expected 5 x 20 finite actions")
        body: dict[str, list[list[float]]] = {}
        for j, side in enumerate(SIDES):
            mapping = FrameMapper(self.profile.arms[side])
            arm: list[list[float]] = []
            grip: list[list[float]] = []
            for part in values[:, 10 * j : 10 * j + 10]:
                if not (0.0 <= part[9] <= 1.0):
                    raise ValueError("Ora closure must be in [0,1]")
                delta = EefPoseController._rot6d_to_matrix(part[3:9], "Ora")
                goal = self.poses[j].copy()
                goal[:3, 3] += part[:3]
                goal[:3, :3] = delta @ self.poses[j][:3, :3]
                ee = np.linalg.inv(self.world) @ goal @ np.linalg.inv(self.tools[j])
                arm.append(mapping.observe(matrix_to_pose(ee)))
                grip.append([float(1.0 - part[9])])
            body[side + "_arm"], body[side + "_gripper"] = arm, grip
        return body

    def preview(self, actions: Any) -> dict[str, Any]:
        return build_dual_trajectory_preview(self.arrays(actions), self.profile, self.info)


class Episode:
    """One v6 WebSocket for all reasoning and action turns in one task."""

    def __init__(
        self,
        url: str,
        prompt: str,
        *,
        profile: RobotProfile | str | Path | None = None,
    ) -> None:
        self.url = url
        self.prompt = prompt
        self.profile = _coerce_profile(profile)
        self.sid = uuid.uuid4().hex
        self.seq = 0
        self.ws: Any = None
        self.hello: dict[str, Any] = {}
        self.decode: dict[str, Any] = {}

    async def send(self, kind: str, **kw: Any) -> None:
        await self.ws.send(pack_message(make_message(kind, self.sid, **kw)))

    async def __aenter__(self) -> Episode:
        self.ws = await websockets.connect(
            self.url,
            compression=None,
            max_size=50_000_000,
            close_timeout=2,
            proxy=None,
        )
        try:
            await asyncio.wait_for(self.start(), 25.0)
            return self
        except BaseException:
            await self.ws.close()
            raise

    async def __aexit__(self, *exc: Any) -> None:
        try:
            if self.ws.close_code is None:
                await self.send("close_episode")
        except websockets.ConnectionClosed:
            pass
        finally:
            await self.ws.close()

    async def start(self) -> None:
        self.hello = hello = unpack_message(await self.ws.recv())
        required = {
            "type": "server_hello",
            "action_space_id": SPACE,
            "state_dim": 20,
            "action_dim": 20,
            "camera_keys": CAMERAS,
            "action_horizon": 5,
            "replan_stride": 5,
            "action_start_offset_steps": 5,
        }
        for k, v in required.items():
            if hello.get(k) != v:
                raise ValueError(f"Unexpected Ora {k}: {hello.get(k)}")
        shapes: dict[str, Any] = {}
        if hello.get("max_image_tokens") is not None:
            shapes["camera_shapes"] = SHAPES
        elif hello["camera_shapes"] != SHAPES:
            raise ValueError("Fixed camera shapes do not match the real preset")
        await self.send(
            "start_episode",
            robot_id=self.profile.machine_id,
            prompt=self.prompt,
            action_space_id=SPACE,
            **shapes,
        )
        self.decode = PRESETS["real"]["decode"] if hello.get("decode_options_override") else {}

    async def step(
        self,
        images: Sequence[bytes],
        state: np.ndarray,
    ) -> tuple[dict[str, Any], np.ndarray | None]:
        hello, decode, stamp = self.hello, self.decode, time.time_ns()
        started = time.monotonic()
        while True:
            seq = self.seq
            await self.send(
                "observation",
                observation_seq=seq,
                capture_time_ns=stamp,
                deadline_budget_ms=3_600_000.0,
                manual=True,
                images=images,
                image_encoding="jpeg",
                state=state,
                **decode,
            )
            while True:
                msg = unpack_message(await self.ws.recv())
                kind = msg["type"]
                if msg["session_id"] != self.sid:
                    raise ValueError("Mismatched episode")
                if kind == "error" or (
                    kind == "observation_status" and msg["status"] in ("rejected", "stale")
                ):
                    raise RuntimeError(str(msg)[:300])
                if kind in ("task_done", "episode_closed"):
                    if kind == "episode_closed" and msg.get("reason") != "task_done":
                        raise RuntimeError(f"Episode closed: {msg.get('reason')}")
                    return {
                        "event": "task_done",
                        "hello": hello,
                        "observation_seq": seq,
                        "elapsed_s": time.monotonic() - started,
                    }, None
                if kind in ("action_chunk", "text_done") and msg["observation_seq"] != seq:
                    raise ValueError("Mismatched capture sequence")
                if kind == "text_done":
                    self.seq += 1
                    break
                if kind == "action_chunk":
                    if msg["action_space_id"] != SPACE or msg["capture_time_ns"] != stamp:
                        raise ValueError("Unmatched action anchor")
                    self.seq += 1
                    return {
                        "event": kind,
                        "hello": hello,
                        "observation_seq": seq,
                        "timing": msg["timing"],
                        "elapsed_s": time.monotonic() - started,
                    }, msg["actions"]


async def predict(
    url: str,
    prompt: str,
    images: Sequence[bytes],
    state: np.ndarray,
    *,
    profile: RobotProfile | str | Path | None = None,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Single-step preview using the same transport as automatic execution."""
    async with Episode(url, prompt, profile=profile) as episode:
        return await episode.step(images, state)


async def main(argv: list[str] | None = None) -> None:
    services = load_services_config()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", default=DEFAULT_ROBOT_PROFILE_ID)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--live", action="store_true", help="GET a matched sample from the local Robot Client")
    src.add_argument("--sample", type=Path, help="Offline sample directory containing observation.json and samples.json")
    p.add_argument("--robot-client", default=services.roboapi_client_url)
    p.add_argument("--frames", type=Path, default=resolve_ora_frames_path())
    p.add_argument("--task", default="Pick up the blue cup.")
    p.add_argument("--port", type=int, help="Local forwarded Ora server port. Omit for input-only mode.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    prof = _coerce_profile(args.robot)
    info, raw, meta = (
        read_live(args.robot_client, profile=prof)
        if args.live
        else load_sample(args.sample, profile=prof)
    )
    frames = json.loads(args.frames.read_text(encoding="utf-8"))
    anchor, images = Anchor(info, frames, profile=prof), model_images(raw)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in zip(KEYS, images, strict=True):
        (args.out / f"{name}.jpg").write_bytes(data)

    def save(name: str, data: Any) -> None:
        (args.out / name).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")

    save(
        "input.json",
        {
            "meta": meta,
            "task": args.task,
            "state": anchor.state.tolist(),
            "frames": frames,
            "source": "live" if args.live else str(args.sample),
            "execution_enabled": False,
        },
    )
    if args.port is not None:
        result, chunk = await asyncio.wait_for(
            predict(
                f"ws://{services.local_host}:{args.port}/",
                args.task,
                images,
                anchor.state,
                profile=prof,
            ),
            timeout=180.0,
        )
        save("response.json", result)
        if chunk is not None:
            save("actions.json", chunk.tolist())
            save("preview.json", anchor.preview(chunk))
    print(f"{args.out} (preview only, no commands sent)")


if __name__ == "__main__":
    asyncio.run(main())
