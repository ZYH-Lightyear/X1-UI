"""X1 -> Ora v6 -> KSystem request preview. No motion transport or YAM hardware."""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
from pathlib import Path
import sys
import time
import urllib.request
import uuid

import jsonschema
import numpy as np
from PIL import Image, ImageOps
import websockets

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = Path(os.getenv("ORA_SOURCE", ROOT / "work/ora-20261216/upstream"))
CLIENT = HERE.parent / "x1_roboapi"
SAMPLE = ROOT / "work/roboapi-home-20261214-2045"
sys.path[:0] = [str(SOURCE), str(CLIENT)]
from ora.robot.protocol import encode_jpeg_rgb, pack_message, unpack_message, make_message
from ora.robot.controllers import EefPoseController
from ora.playground.presets import PRESETS, JPEG_QUALITY
from geometry import FrameMap, GripperMap, matrix_from_pose7, pose7, pose9
from task_plan import build_preview

SPACE = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
CAMERAS = ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]
SHAPES = [[540, 960, 3], [360, 640, 3], [360, 640, 3]]
SIDES = ("left", "right")
KEYS = ("ego", "left", "right")
CONFIG = json.loads((CLIENT / "config.json").read_text())


def load_sample(folder):
    meta = json.loads((folder / "observation.json").read_text())["x1_metadata"]
    samples = json.loads((folder / "samples.json").read_text())
    match = next(s for s in samples if s["boot"] == meta["server_boot_id"]
                 and s["machine"] == CONFIG["machine_id"]
                 and str(s["info"]["sensor_sequence"]) == str(meta["sensor_sequence"]))
    return match["info"], [(folder / (k + ".jpg")).read_bytes() for k in KEYS], meta


def read_live():
    """Only read the local X1 subscription, and pair the same sensor sample."""
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(route):
        with client.open("http://127.0.0.1:18766/v1/" + route, timeout=3) as r:
            return json.load(r)

    for _ in range(10):
        try:
            obs = get("observation")
            diag = get("diagnostics")
        except urllib.error.HTTPError as e:
            if e.code != 409:
                raise
            time.sleep(0.15)
            continue
        meta = obs["x1_metadata"]
        info = diag["robot_info"]
        if (diag["adapter"]["machine_id"] == CONFIG["machine_id"]
                and diag["server_boot_id"] == meta["server_boot_id"]
                and info["sensor_sequence"] == meta["sensor_sequence"] and not info["sensor_stale"]):
            return info, [base64.b64decode(obs["camera_" + k].split(",")[-1], validate=True)
                          for k in KEYS], meta
    raise RuntimeError("No matched X1 frame. Check camera freshness and telemetry.")


def station_images(raw):
    result = []
    for index, data in enumerate(raw):
        im = Image.open(io.BytesIO(data)).convert("RGB")
        # Match the real preset even when the Robot Client relays half-resolution JPEGs.
        rgb = ImageOps.fit(im, (1280, 720), method=Image.Resampling.LANCZOS)
        rgb = (rgb.crop((160, 180, 1120, 720)) if index == 0 else
               rgb.resize((640, 360), Image.Resampling.BOX))
        result.append(np.asarray(rgb))
    return result


def model_images(raw):
    return [encode_jpeg_rgb(image, quality=JPEG_QUALITY) for image in station_images(raw)]


class Anchor:
    """T_world_grasp = T_world_base @ T_base_ee @ T_ee_grasp. Units m, xyzw."""

    def __init__(self, info, frames):
        self.info = info
        self.world = matrix_from_pose7(frames["world_from_base"])
        self.tools = [matrix_from_pose7(frames["ee_from_grasp"][s]) for s in SIDES]
        self.poses = []
        row = []
        for j, side in enumerate(SIDES):
            a = info["arms"][j]
            t = self.world @ matrix_from_pose7(a["ee_xquat_in_base"]) @ self.tools[j]
            self.poses.append(t)
            opening = GripperMap(CONFIG["grippers"][side]).observe(a["gripper_angle"])
            row.extend([*pose9(t), 1 - opening])
        self.state = np.asarray(row, dtype=np.float32)

    def arrays(self, actions):
        values = np.asarray(actions, dtype=float)
        if values.shape != (5, 20) or not np.isfinite(values).all():
            raise ValueError("Expected 5 x 20 finite actions")
        body = {}
        for j, side in enumerate(SIDES):
            mapping = FrameMap(CONFIG["arms"][side])
            arm, grip = [], []
            for part in values[:, 10*j:10*j+10]:
                if not 0 <= part[9] <= 1:
                    raise ValueError("Ora closure must be in [0,1]")
                delta = EefPoseController._rot6d_to_matrix(part[3:9], "Ora")
                goal = self.poses[j].copy()
                goal[:3, 3] += part[:3]
                goal[:3, :3] = delta @ self.poses[j][:3, :3]
                ee = np.linalg.inv(self.world) @ goal @ np.linalg.inv(self.tools[j])
                arm.append(mapping.observe(pose7(ee)))
                grip.append([float(1 - part[9])])
            body[side + "_arm"], body[side + "_gripper"] = arm, grip
        return body

    def preview(self, actions):
        out = build_preview(self.arrays(actions), CONFIG, self.info)
        schema = json.loads((ROOT / "work/ksystem-protocol-schema.txt").read_text())
        jsonschema.validate(out["native_request"], schema["methods"]["execute_manipulation"]["params"])
        return out


class Episode:
    """One v6 WebSocket for all reasoning and action turns in one task."""

    def __init__(self, url, prompt):
        self.url, self.prompt = url, prompt
        self.sid = uuid.uuid4().hex
        self.seq = 0

    async def send(self, kind, **kw):
        await self.ws.send(pack_message(make_message(kind, self.sid, **kw)))

    async def __aenter__(self):
        self.ws = await websockets.connect(self.url, compression=None, max_size=50000000,
                                           close_timeout=2, proxy=None)
        try:
            await asyncio.wait_for(self.start(), 25)
            return self
        except BaseException:
            await self.ws.close()
            raise

    async def __aexit__(self, *exc):
        try:
            if self.ws.close_code is None:
                await self.send("close_episode")
        except websockets.ConnectionClosed:
            pass
        finally:
            await self.ws.close()

    async def start(self):
        self.hello = hello = unpack_message(await self.ws.recv())
        required = dict(type="server_hello", action_space_id=SPACE, state_dim=20, action_dim=20,
                        camera_keys=CAMERAS, action_horizon=5, replan_stride=5, action_start_offset_steps=5)
        for k, v in required.items():
            if hello.get(k) != v:
                raise ValueError(f"Unexpected Ora {k}: {hello.get(k)}")
        shapes = {}
        if hello.get("max_image_tokens") is not None:
            shapes["camera_shapes"] = SHAPES
        elif hello["camera_shapes"] != SHAPES:
            raise ValueError("Fixed camera shapes do not match the real preset")
        await self.send("start_episode", robot_id=CONFIG["machine_id"], prompt=self.prompt, action_space_id=SPACE, **shapes)
        self.decode = PRESETS["real"]["decode"] if hello.get("decode_options_override") else {}

    async def step(self, images, state):
        hello, decode, stamp = self.hello, self.decode, time.time_ns()
        started = time.monotonic()
        while True:
            seq = self.seq
            await self.send("observation", observation_seq=seq, capture_time_ns=stamp, deadline_budget_ms=3600000.,
                       manual=True, images=images, image_encoding="jpeg", state=state, **decode)
            while True:
                msg = unpack_message(await self.ws.recv())
                kind = msg["type"]
                if msg["session_id"] != self.sid:
                    raise ValueError("Mismatched episode")
                if kind == "error" or (kind == "observation_status" and msg["status"] in ("rejected","stale")):
                    raise RuntimeError(str(msg)[:300])
                if kind in ("task_done", "episode_closed"):
                    if kind == "episode_closed" and msg.get("reason") != "task_done":
                        raise RuntimeError(f"Episode closed: {msg.get('reason')}")
                    return {"event": "task_done", "hello": hello, "observation_seq":seq,
                            "elapsed_s":time.monotonic()-started}, None
                if kind in ("action_chunk", "text_done") and msg["observation_seq"] != seq:
                    raise ValueError("Mismatched capture sequence")
                if kind == "text_done":
                    self.seq += 1
                    break
                if kind == "action_chunk":
                    if msg["action_space_id"] != SPACE or msg["capture_time_ns"] != stamp:
                        raise ValueError("Unmatched action anchor")
                    self.seq += 1
                    return dict(event=kind, hello=hello, observation_seq=seq, timing=msg["timing"],
                                elapsed_s=time.monotonic()-started), msg["actions"]


async def predict(url, prompt, images, state):
    """Single-step preview using the same transport as automatic execution."""
    async with Episode(url, prompt) as episode:
        return await episode.step(images, state)


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--live", action="store_true", help="GET a matched sample from the local Robot Client")
    src.add_argument("--sample", type=Path, default=SAMPLE)
    p.add_argument("--frames", type=Path, default=HERE / "frames.json")
    p.add_argument("--task", default="Pick up the blue cup.")
    p.add_argument("--port", type=int, help="Local forwarded Ora server port. Omit for input-only mode.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    info, raw, meta = read_live() if args.live else load_sample(args.sample)
    frames = json.loads(args.frames.read_text())
    anchor, images = Anchor(info, frames), model_images(raw)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in zip(KEYS, images, strict=True):
        (args.out / f"{name}.jpg").write_bytes(data)
    def save(name, data):
        (args.out / name).write_text(json.dumps(data, indent=2, allow_nan=False))
    save("input.json", dict(meta=meta, task=args.task, state=anchor.state.tolist(), frames=frames,
                            source="live" if args.live else str(args.sample), execution_enabled=False))
    if args.port is not None:
        result, chunk = await asyncio.wait_for(
            predict(f"ws://127.0.0.1:{args.port}/", args.task, images, anchor.state), timeout=180)
        save("response.json", result)
        if chunk is not None:
            save("actions.json", chunk.tolist())
            save("preview.json", anchor.preview(chunk))
    print(f"{args.out} (preview only, no commands sent)")


if __name__ == "__main__":
    asyncio.run(main())
