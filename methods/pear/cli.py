#!/usr/bin/env python3
"""X1 observation, VLM action proposals, and gated KSystem execution CLI.

Only ``run --execute`` sends motion. Importing this module has no side effects.
All robot connection & token paths come from ``x1_core.profile.load_profile()``.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Callable, Mapping
import concurrent.futures
import importlib.resources
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
from typing import Any
import urllib.request
import zipfile
import zlib

import numpy as np

from methods.pear.remote_capture import healthy
from x1_core.kinematics.requests import build_dual_xquat_move, build_xquat_move
from x1_core.kinematics.transforms import (
    KinematicChain,
    head_camera_in_base,
    quat_to_rpy_xyz,
    rpy_xyz_to_quat,
)
from x1_core.profile import RobotProfile, load_profile
from x1_core.remote.ssh import (
    HeadRGBDCapture,
    build_ssh_base_argv,
    capture_head_rgbd,
)


HERE = Path(__file__).resolve().parent
DEFAULT_ROBOT_PROFILE_ID = "x1_106_v2"
ARM_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")
PARTS = ("left_arm", "right_arm", "left_gripper", "right_gripper")


def _coerce_profile(profile: RobotProfile | str | Path | None = None) -> RobotProfile:
    if isinstance(profile, RobotProfile):
        return profile
    return load_profile(DEFAULT_ROBOT_PROFILE_ID if profile is None else profile)


def dump(path: str | Path, value: Any) -> None:
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _build_remote_python_bundle() -> str:
    core_pkg = importlib.resources.files("x1_core")
    wire_src = core_pkg.joinpath("protocol", "wire.py").read_text(encoding="utf-8")
    native_src = core_pkg.joinpath("protocol", "native.py").read_text(encoding="utf-8")
    worker_src = (
        importlib.resources.files("methods.pear")
        .joinpath("remote_capture.py")
        .read_text(encoding="utf-8")
    )
    lines = [
        "import sys, types",
        "pkg = types.ModuleType('x1_core'); pkg.__path__ = []; sys.modules['x1_core'] = pkg",
        "proto = types.ModuleType('x1_core.protocol'); proto.__path__ = []; sys.modules['x1_core.protocol'] = proto",
    ]
    for short_name, full_name, text in (
        ("wire", "x1_core.protocol.wire", wire_src),
        ("native", "x1_core.protocol.native", native_src),
    ):
        lines.append(
            f"m = types.ModuleType({full_name!r}); "
            f"sys.modules[{full_name!r}] = m; sys.modules[{short_name!r}] = m; "
            f"exec({text!r}, m.__dict__)"
        )
    lines.append(
        f"w = types.ModuleType('__main__'); w.__name__ = '__main__'; exec({worker_src!r}, w.__dict__)"
    )
    payload = base64.b64encode(zlib.compress("\n".join(lines).encode("utf-8"))).decode("ascii")
    return f"import base64,zlib;exec(zlib.decompress(base64.b64decode({payload!r})))"


def _capture_head_via_camera_gst(
    prof: RobotProfile,
    *,
    robot_state: Mapping[str, Any] | None = None,
    capture_fn: Callable[[RobotProfile], HeadRGBDCapture] | None = None,
) -> bytes:
    """Capture synchronized head RGB-D directly via ``camera_gst`` when KSystem App (8989) is absent."""
    state = (
        dict(robot_state)
        if robot_state is not None
        else remote("status", profile=prof)
    )
    fn = capture_head_rgbd if capture_fn is None else capture_fn
    cap = fn(prof)
    depth_m = cap.depth_mm.astype(np.float32) * np.float32(0.001)
    fx, fy, cx, cy = cap.intrinsics
    intrinsics_depth = {
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
    }

    robot_info = state.get("robot_info", {})
    joints = robot_info.get("motor_angles_rad")
    sample_ts = int(robot_info.get("sample_timestamp_ns") or cap.pair_timestamp_ns)

    geometry: dict[str, Any] = {"valid": False, **intrinsics_depth}
    if (
        isinstance(joints, list)
        and prof.calibrations.kinematic_chain_path is not None
        and prof.calibrations.camera_calibration_path is not None
    ):
        chain = KinematicChain.from_profile(prof)
        cam_cal = prof.load_camera_calibration()
        T_base_cam = head_camera_in_base(
            joints, chain, cam_cal["extrinsics"]["head"]
        )
        geometry = {
            "valid": True,
            "camera_to_base_rotation": T_base_cam[:3, :3].reshape(-1).tolist(),
            "camera_to_base_translation": T_base_cam[:3, 3].tolist(),
            **intrinsics_depth,
        }

    meta = {
        "camera": {
            "valid": True,
            "source_timestamp_ns": cap.pair_timestamp_ns,
            "calibration": {"head_angles": {"sample_timestamp_ns": sample_ts}},
        },
        "depth": {
            "valid": True,
            "source_timestamp_ns": cap.pair_timestamp_ns,
            "encoding": "float32_m",
            "width": int(depth_m.shape[1]),
            "height": int(depth_m.shape[0]),
        },
        "geometry": geometry,
        "robot": {
            "valid": True,
            "stale": False,
            "sensor_stale": bool(robot_info.get("sensor_stale", False)),
            "source_timestamp_ns": sample_ts,
        },
        "pair_timestamp_ns": cap.pair_timestamp_ns,
        "pair_timestamp_mono_ns": cap.pair_timestamp_mono_ns,
        "sync_delta_ns": cap.sync_delta_ns,
        "intrinsics_depth": intrinsics_depth,
        "depth_unit": "m",
        "depth_shape": list(depth_m.shape),
        "projection_convention": "camera_gst synchronized head RGB-D + calibrated FK extrinsics",
        "cross_camera_hardware_sync": False,
    }

    npy_buf = io.BytesIO()
    np.save(npy_buf, depth_m, allow_pickle=False)

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("head/rgb.jpg", cap.jpeg_bytes)
        zf.writestr("head/depth.npy", npy_buf.getvalue())
        zf.writestr("head/meta.json", json.dumps(meta).encode("utf-8"))
    return zip_buf.getvalue()


def remote(
    op: str,
    payload: Mapping[str, Any] | None = None,
    *,
    profile: RobotProfile | str | Path | None = None,
) -> Any:
    prof = _coerce_profile(profile)
    ctrl = prof.controller
    cams = prof.cameras
    if op == "head" and (ctrl.app_port is None or not ctrl.app_runtime_config_path):
        state_hint = (payload or {}).get("robot_state") if payload else None
        return _capture_head_via_camera_gst(prof, robot_state=state_hint)
    code = _build_remote_python_bundle()
    command = "python3 -c " + shlex.quote(code)
    if op == "hands":
        command = (
            f"ssh -T -o BatchMode=yes -o ConnectTimeout={prof.ssh.connect_timeout_s} "
            f"{shlex.quote(prof.ssh.handcam_jump_host)} {shlex.quote(command)}"
        )
    argv = [*build_ssh_base_argv(prof), command]
    wire_payload: dict[str, Any] = {
        "op": op,
        "host": ctrl.loopback_host,
        "port": ctrl.manipulation_port,
        "ws_path": ctrl.manipulation_ws_path,
        "token_path": ctrl.token_path,
        "app_port": ctrl.app_port,
        "app_ws_path": ctrl.app_ws_path,
        "app_runtime_config_path": ctrl.app_runtime_config_path,
        "camera_python_path": ctrl.camera_python_path,
        "motor_count": prof.motor_count,
        "hand_pairs": cams.pairs["hands"],
        "warmup_frames": cams.warmup_frames,
        "sync_max_delta_ns": cams.sync_max_delta_ns,
        **(dict(payload) if payload is not None else {}),
    }
    proc = subprocess.run(
        argv,
        input=json.dumps(wire_payload).encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=310.0 if op == "execute" else 65.0,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace")[-3000:])
    if op in ("head", "hands"):
        return proc.stdout
    return json.loads(proc.stdout)


def extract(data: bytes, dest: Path) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            p = Path(name)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError("Unsafe archive path")
            out = dest / p
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(name))


def capture(
    dest: str | Path,
    *,
    profile: RobotProfile | str | Path | None = None,
) -> dict[str, Any]:
    prof = _coerce_profile(profile)
    dest_path = Path(dest)
    dest_path.mkdir(parents=True, exist_ok=False)
    started = time.time()
    before = remote("status", profile=prof)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        futures = {
            pool.submit(
                remote,
                op,
                {"robot_state": before} if op == "head" else None,
                profile=prof,
            ): op
            for op in ("head", "hands")
        }
        for f in concurrent.futures.as_completed(futures):
            extract(f.result(), dest_path)
    after = remote("status", profile=prof)
    if before["server_boot_id"] != after["server_boot_id"]:
        raise RuntimeError("Controller restarted during capture")
    obs = {
        "capture_started_unix_s": started,
        "received_unix_s": time.time(),
        "capture_window_s": time.time() - started,
        "before": before,
        **after,
        "cross_camera_hardware_sync": False,
    }
    dump(dest_path / "observation.json", obs)
    return obs


def rpy(q: list[float] | tuple[float, ...]) -> list[float]:
    return quat_to_rpy_xyz(q)


def quat(angles: list[float] | tuple[float, ...]) -> list[float]:
    return rpy_xyz_to_quat(angles)


def validate_action(action: Any) -> dict[str, dict[str, float | int]]:
    if not isinstance(action, dict) or set(action) != set(PARTS):
        raise ValueError("Exactly four action parts required")
    for part in PARTS:
        keys = ARM_KEYS if part.endswith("_arm") else ("width",)
        if not isinstance(action[part], dict) or set(action[part]) != set(keys):
            raise ValueError("Invalid quantities: " + part)
        if any(
            type(v) not in (float, int) or not math.isfinite(v)
            for v in action[part].values()
        ):
            raise ValueError("Action values must be finite numbers")
    return action


def parse_action(text: str) -> dict[str, dict[str, float | int]]:
    blocks = re.findall(r"```json\s*(.*?)\s*```", text, re.S)
    if blocks:
        if len(blocks) != 1 or text[text.rfind("```") + 3 :].strip():
            raise ValueError("Exactly one final JSON block required")
        text = blocks[0]

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for k, v in pairs:
            if k in d:
                raise ValueError("Duplicate JSON key")
            d[k] = v
        return d

    return validate_action(json.loads(text, object_pairs_hook=unique))


def plan(
    action: Mapping[str, Any],
    obs: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    validated = validate_action(dict(action))
    arms = obs["robot_info"]["arms"]
    if len(arms) != 2:
        raise ValueError("Expected two arms")

    targets: list[tuple[list[float], list[float]]] = []
    changed: list[bool] = []
    for i, part in enumerate(PARTS[:2]):
        d = validated[part]
        xyz = [d[k] / 100.0 for k in ARM_KEYS[:3]]
        dr = [d[k] for k in ARM_KEYS[3:]]
        if math.sqrt(sum(x * x for x in xyz)) > cfg["max_translation_m"]:
            raise ValueError("Translation exceeds step bound")
        if max(map(abs, dr)) > cfg["max_rotation_rad"]:
            raise ValueError("Rotation exceeds step bound")
        old = arms[i]["ee_xquat_in_base"]
        angles = rpy(old[3:])
        if abs(angles[1]) > 1.48 and any(dr):
            raise ValueError("RPY near singularity; choose a different representation")
        pos = [old[j] + xyz[j] for j in range(3)]
        bounds = cfg.get("workspace_base_m")
        if bounds is not None and any(
            not (lo <= x <= hi) for x, (lo, hi) in zip(pos, bounds)
        ):
            raise ValueError("Target outside configured workspace")
        targets.append((pos, quat([angles[j] + dr[j] for j in range(3)])))
        changed.append(any(d.values()))

    commands: list[dict[str, Any]] = []
    lin_vel = float(cfg["linear_velocity_mps"])
    ang_vel = float(cfg["angular_velocity_rad_s"])
    if all(changed):
        commands.append(
            build_dual_xquat_move(
                targets[0][0],
                targets[0][1],
                targets[1][0],
                targets[1][1],
                position_frame="base_link",
                orientation_frame="base_link",
                ik_domain="auto",
                linear_velocity_mps=lin_vel,
                angular_velocity_rad_s=ang_vel,
                motion_planning=True,
                completion_policy="settled",
                execution_policy="enqueue",
            )
        )
    elif any(changed):
        arm_idx = changed.index(True)
        move_cmd = build_xquat_move(
            arm_idx,
            targets[arm_idx][0],
            targets[arm_idx][1],
            position_frame="base_link",
            orientation_frame="base_link",
            ik_domain="auto",
            linear_velocity_mps=lin_vel,
            angular_velocity_rad_s=ang_vel,
            motion_planning=True,
            completion_policy="settled",
            execution_policy="enqueue",
            locked_joints=None,
        )
        # Match PEAR base_link schema payload (no interpolation override required when omitted, or linear)
        commands.append(move_cmd)

    for i, part in enumerate(PARTS[2:]):
        width = validated[part]["width"]
        if width:
            cal = cfg["grippers"][str(i)]
            target = cal["open_native" if width > 0 else "close_native"]
            if target is None or cal["max_current"] is None:
                raise ValueError("Gripper endpoints/current not calibrated; no command generated")
            commands.append(
                {
                    "SetGripperReq": {
                        "arm_id": i,
                        "angle": float(target),
                        "timeout": 5.0,
                        "check": True,
                        "max_current": float(cal["max_current"]),
                    }
                }
            )
    return {
        "commands": commands,
        "server_boot_id": obs["server_boot_id"],
        "reference_arms": arms,
        "workspace_configured": cfg.get("workspace_base_m") is not None,
        "note": "Offline conversion only. Bounds do not prove the path is collision-free.",
    }


def state_for_model(obs: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for i, side in enumerate(("left", "right")):
        a = obs["robot_info"]["arms"][i]
        q = a["ee_xquat_in_base"]
        out[side + "_arm"] = dict(zip(ARM_KEYS, [v * 100.0 for v in q[:3]] + rpy(q[3:])))
        out[side + "_gripper"] = {
            "position_native": a["gripper_angle"],
            "width_cm": None,
            "grasped_signal": a.get("grasped"),
        }
    return out


def observation_ready(obs: Mapping[str, Any], *, expected_motor_count: int = 21) -> None:
    healthy(obs, expected_motor_count=expected_motor_count)
    healthy(obs["before"], expected_motor_count=expected_motor_count)
    old = obs["before"]["robot_info"]
    new = obs["robot_info"]
    if old["sensor_sequence"] == new["sensor_sequence"]:
        raise RuntimeError("Sensor sequence did not advance")
    if not (0 <= obs["robot_monotonic_ns"] - int(new["sample_timestamp_ns"]) < 250_000_000):
        raise RuntimeError("Robot state timestamp too old or clock domain changed")
    for a, b in zip(old["arms"], new["arms"]):
        p, q = a["ee_xquat_in_base"], b["ee_xquat_in_base"]
        if (
            sum((p[i] - q[i]) ** 2 for i in range(3)) ** 0.5 > 0.005
            or abs(sum(p[i] * q[i] for i in range(3, 7))) < 0.999
        ):
            raise RuntimeError("Robot moved during sequential camera capture")


def model_proposal(
    folder: str | Path,
    task: str,
    provider: str,
    effort: str,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, float | int]]:
    folder_path = Path(folder)
    obs = json.loads((folder_path / "observation.json").read_text(encoding="utf-8"))
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": json.dumps(
                {
                    "task": task,
                    "state": state_for_model(obs),
                    "capture_window_s": obs["capture_window_s"],
                    "history": history or [],
                    "camera_note": "Views are sequential, not hardware synchronized. Hand images use the left optical eye.",
                }
            ),
        }
    ]
    for name in ("head", "left", "right"):
        content.append({"type": "text", "text": name + " camera"})
        url = "data:image/jpeg;base64," + base64.b64encode(
            (folder_path / name / "rgb.jpg").read_bytes()
        ).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": url}})
    prompt = (HERE / "prompts" / "x1-system.md").read_text(encoding="utf-8")
    if provider == "openai":
        endpoint = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/responses"
        key = os.environ["OPENAI_API_KEY"]
        model = os.getenv("OPENAI_MODEL", "gpt-6-astra")
        converted = [
            {"type": "input_text", "text": v["text"]}
            if v["type"] == "text"
            else {"type": "input_image", "image_url": v["image_url"]["url"]}
            for v in content
        ]
        payload: dict[str, Any] = {
            "model": model,
            "instructions": prompt,
            "input": [{"role": "user", "content": converted}],
            "reasoning": {"effort": effort},
            "max_output_tokens": 32768,
            "store": False,
        }
    else:
        if effort != "xhigh":
            raise ValueError("This PEAR adapter follows the upstream xhigh recipe")
        endpoint = os.environ["PEAR_BASE_URL"].rstrip("/") + "/chat/completions"
        key = os.getenv("PEAR_API_KEY", "EMPTY")
        model = os.getenv("PEAR_MODEL", "qwen3_8_27b")
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": content},
            ],
            "max_tokens": 32768,
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": effort},
        }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240.0) as resp:
        result = json.load(resp)
    if provider == "openai":
        if result.get("status") != "completed":
            raise RuntimeError("Model response incomplete")
        text = "\n".join(
            c["text"]
            for item in result.get("output", [])
            if item.get("type") == "message"
            for c in item.get("content", [])
            if c.get("type") == "output_text"
        )
    else:
        choice = result["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise RuntimeError("Model response truncated")
        text = choice["message"]["content"]
    action = parse_action(text)
    dump(folder_path / "action.json", action)
    dump(
        folder_path / "model-meta.json",
        {"provider": provider, "model": model, "effort": effort, "usage": result.get("usage")},
    )
    return action


def load_config(path: str | Path) -> dict[str, Any]:
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    for k in (
        "max_translation_m",
        "max_rotation_rad",
        "linear_velocity_mps",
        "angular_velocity_rad_s",
    ):
        if type(c[k]) not in (int, float) or not math.isfinite(c[k]) or c[k] <= 0:
            raise ValueError("Invalid " + k)
    bounds = c.get("workspace_base_m")
    if bounds is not None:
        if len(bounds) != 3 or any(
            len(b) != 2
            or any(type(x) not in (float, int) or not math.isfinite(x) for x in b)
            or b[0] >= b[1]
            for b in bounds
        ):
            raise ValueError("Workspace requires three finite [min,max] intervals")
    for cal in c["grippers"].values():
        if "open_rad" in cal or "close_rad" in cal:
            raise ValueError(
                "Legacy gripper unit labels are ambiguous; verify native units and migrate to open_native/close_native"
            )
        for key, value in cal.items():
            if value is not None and (
                type(value) not in (float, int) or not math.isfinite(value)
            ):
                raise ValueError("Invalid gripper " + key)
        if cal["max_current"] is not None and cal["max_current"] <= 0:
            raise ValueError("Invalid gripper current")
    return c


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", default=DEFAULT_ROBOT_PROFILE_ID)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("cancel", help="Cancel controller resources; requires exclusive task ownership")
    c_parser = sub.add_parser("capture")
    c_parser.add_argument("--out", required=True)
    p_parser = sub.add_parser("plan")
    p_parser.add_argument("--observation", required=True)
    p_parser.add_argument("--action", required=True)
    p_parser.add_argument("--config", default=str(HERE / "config.example.json"))
    p_parser.add_argument("--out", required=True)
    for name in ("infer", "run"):
        sub_p = sub.add_parser(name)
        sub_p.add_argument("--task", required=True)
        sub_p.add_argument("--provider", choices=["openai", "pear"], default="openai")
        sub_p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="xhigh")
        if name == "infer":
            sub_p.add_argument("--observation-dir", required=True)
        else:
            sub_p.add_argument("--out", required=True)
            sub_p.add_argument("--steps", type=int, default=10)
            sub_p.add_argument("--config", default=str(HERE / "config.example.json"))
            sub_p.add_argument("--execute", action="store_true")

    args = p.parse_args(argv)
    prof = _coerce_profile(args.robot)

    if args.cmd in ("status", "cancel"):
        print(json.dumps(remote(args.cmd, profile=prof), ensure_ascii=False, indent=2))
    elif args.cmd == "capture":
        capture(args.out, profile=prof)
        print("Saved observation to " + args.out)
    elif args.cmd == "plan":
        result = plan(
            json.loads(Path(args.action).read_text(encoding="utf-8")),
            json.loads(Path(args.observation).read_text(encoding="utf-8")),
            load_config(args.config),
        )
        dump(args.out, result)
        print("Saved offline plan to " + args.out)
    elif args.cmd == "infer":
        model_proposal(args.observation_dir, args.task, args.provider, args.effort)
        print("Saved action proposal; no motion sent")
    elif args.cmd == "run":
        cfg = load_config(args.config)
        if not (1 <= args.steps <= 25):
            raise ValueError("Steps must be 1..25")
        root = Path(args.out)
        root.mkdir(parents=True, exist_ok=False)
        history: list[dict[str, Any]] = []
        for step in range(args.steps):
            if (root / "STOP").exists():
                break
            folder = root / ("%03d" % step)
            obs = capture(folder, profile=prof)
            if args.execute:
                observation_ready(obs, expected_motor_count=prof.motor_count)
            action = model_proposal(folder, args.task, args.provider, args.effort, history)
            proposal = plan(action, obs, cfg)
            dump(folder / "plan.json", proposal)
            if not args.execute:
                print("Preview completed; no motion sent. " + str(folder))
                break
            if (root / "STOP").exists():
                break
            if time.time() - obs["capture_started_unix_s"] > 300.0:
                raise RuntimeError("Observation expired during model inference")
            if not proposal["commands"]:
                print("Model proposed no change; stopped without claiming task success")
                break
            result = remote("execute", proposal, profile=prof)
            dump(folder / "execution.json", result)
            history.append(
                {
                    "step": step,
                    "observed_state": state_for_model(obs),
                    "action": action,
                    "execution_results": result["results"],
                    "measured_after": state_for_model(result["after"]),
                }
            )
        print("Loop ended. See recorded frames and results; task success needs verification.")


if __name__ == "__main__":
    main()
