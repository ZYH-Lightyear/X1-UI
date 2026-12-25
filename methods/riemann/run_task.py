"""X1 RGB-D input and H20 transport for upstream Riemann-RUA. Preview by default; only ``--live`` moves."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import nullcontext
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any

import numpy as np
from PIL import Image

from methods.riemann.live_link import serve
from methods.riemann.recorder import Recorder
from x1_core.backend import (
    MonitorClient,
    OperatorStop,
    X1RobotBackend,
    export_letterbox_observation,
    observe_with_head_rgbd,
)
from x1_core.profile import ENV_ROBOT, load_profile
from x1_core.services import ServiceConfig, load_services_config


def build_h20_command_prefix(services: ServiceConfig) -> tuple[str, str, str]:
    remote_dir = services.h20.workspace("riemann")
    remote_py = services.h20.workspace("riemann_python")
    api_base = f"http://{services.h20.loopback_host}:{services.riemann_vllm_port}/v1"
    prefix = (
        f"cd {remote_dir} && "
        f'export PYTHONPATH=$PWD/policy/Riemann-RUA/runtime/src CUDA_VISIBLE_DEVICES="" '
        f"OPENBLAS_NUM_THREADS=1 RIEMANN_RUA_API_BASE={api_base} && "
        f"{remote_py} -Bu "
    )
    return services.h20_ssh_host, remote_dir, prefix


def load_snapshot(
    folder: str | Path,
) -> tuple[dict[str, Image.Image], dict[str, Any], dict[str, Any] | None]:
    snap_dir = Path(folder)
    images = {
        k: Image.open(snap_dir / f"{k}.png").convert("RGB")
        for k in ("head", "left_wrist", "right_wrist")
    }
    obs = json.loads((snap_dir / "observation.json").read_text(encoding="utf-8"))
    packet: dict[str, Any] | None = None
    npz_path = snap_dir / "head.npz"
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as data:
            if int(data["stamp"]) == obs.get("head_pair_timestamp_ns"):
                packet = dict(data)
    return images, obs, packet


def preview(robot: X1RobotBackend, intent: Mapping[str, Any]) -> dict[str, Any]:
    tool = intent["tool"]
    args = intent["args"]
    kw = intent["kwargs"]
    if tool == "goto":
        if kw.get("path") == "swing":
            return {"status": "intent only", "intent": dict(intent)}
        params = {
            k: kw[k]
            for k in ("by", "pitch", "yaw", "roll", "path", "grip")
            if k in kw
        }
        reply = robot.goto(*args, **params, dry_run=True)
    elif tool == "gripper":
        reply = robot.gripper(*args, dry_run=True)
    else:
        return {"status": "intent only", "intent": dict(intent)}
    return {
        "status": "preview",
        "intent": dict(intent),
        "request": reply.request,
        "executed": False,
    }


def main() -> None:
    services = load_services_config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", nargs="?")
    ap.add_argument(
        "--robot",
        default=os.environ.get(ENV_ROBOT, "x1_311_v3"),
        help="Robot profile ID or JSON path (default: X1_ROBOT or x1_311_v3)",
    )
    ap.add_argument(
        "--runs-dir",
        type=Path,
        default=services.riemann_data_dir,
        help="Local directory for episode logs (default from configs/services.json)",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--live",
        action="store_true",
        help="Execute an official episode on the physical X1",
    )
    mode.add_argument(
        "--check-link",
        action="store_true",
        help="Read-only KSystem and H20 round trip",
    )
    mode.add_argument(
        "--snapshot",
        type=Path,
        help="Archived X1 observation directory, no camera connection",
    )
    ap.add_argument("--no-record", action="store_true")
    args = ap.parse_args()

    if args.check_link:
        args.task = "Read-only X1 connection check"
    elif not (args.task or "").strip():
        ap.error("task text required")

    profile = load_profile(args.robot)
    host, remote_root, remote_prefix = build_h20_command_prefix(services)
    monitor_client = MonitorClient(services=services)

    def interrupt(*_: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    prefix = "link-" if args.check_link else "task-"
    run_dir = args.runs_dir / datetime.now().strftime(f"{prefix}%Y%m%d-%H%M%S-%f")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(run_dir, flush=True)
    recording = not (args.check_link or args.no_record or args.snapshot)

    with (
        (run_dir / "events.jsonl").open("w", encoding="utf-8") as stream,
        (
            Recorder(run_dir, monitor_client=monitor_client, services=services)
            if recording
            else nullcontext()
        ),
    ):

        def log(**event: Any) -> None:
            print(
                json.dumps({"time": time.time(), **event}, ensure_ascii=False),
                file=stream,
                flush=True,
            )

        log(
            task=args.task,
            live=args.live,
            pid=os.getpid(),
            robot=profile.profile_id,
            machine_id=profile.machine_id,
            model="Riemann-RUA-27B",
            recording=recording,
            protocol="Official HarnessEpisode / X1",
            prompt_variant="x1",
            prompt_revision="x1-v4",
            source="snapshot" if args.snapshot else "monitor",
        )

        def capture(robot_obj: X1RobotBackend) -> tuple[str, Path]:
            images, obs, packet = (
                robot_obj.images,
                robot_obj.obs,
                robot_obj.depth,
            )
            seq = str(obs["sequence"])
            dest = run_dir / seq
            dest.mkdir(exist_ok=True)
            for cam_key, image in images.items():
                image.save(dest / f"{cam_key}.png")
            if packet is not None:
                np.savez_compressed(dest / "head.npz", **packet)
            log(
                head_depth=packet is not None,
                sequence=seq,
                stamp=obs.get("head_pair_timestamp_ns"),
            )
            (dest / "observation.json").write_text(
                json.dumps(obs), encoding="utf-8"
            )
            folder = run_dir / "rgb"
            export_letterbox_observation(
                folder, args.task, robot_obj, profile=profile
            )
            return seq, folder

        robot: X1RobotBackend | None = None
        try:
            connected = bool(args.live or args.check_link)
            if connected:
                robot = X1RobotBackend(
                    profile,
                    live=True,
                    task=args.task,
                    monitor_client=monitor_client,
                    services=services,
                    cancel_reason="riemann_user_stop",
                )
                robot.sync_state()
                robot.start = robot.state()
                print("KSystem action and stop sessions connected", flush=True)
            else:
                sample = (
                    load_snapshot(args.snapshot)
                    if args.snapshot
                    else observe_with_head_rgbd(profile, monitor_client)
                )
                robot = X1RobotBackend(
                    profile,
                    live=False,
                    sample=sample,
                    task=args.task,
                    monitor_client=monitor_client,
                    services=services,
                )
            seq, _ = capture(robot)
            remote_subpath = f"runs/x1/{run_dir.name}"
            subprocess.run(
                [
                    "scp",
                    "-qr",
                    str(run_dir / "rgb"),
                    f"{host}:{remote_root}/{remote_subpath}",
                ],
                check=True,
            )
            if connected:
                cmd = (
                    f"{remote_prefix}runs/x1/x1_live.py {remote_subpath}"
                    + (" --check-link" if args.check_link else "")
                )
                serve(host, cmd, robot, args.live, capture, seq, log)
                robot.close()
                robot = None
                if args.check_link:
                    return
            else:
                cmd = f"{remote_prefix}runs/x1/official_events.py {remote_subpath}"
                with subprocess.Popen(
                    ["ssh", "-T", "-o", "BatchMode=yes", host, cmd],
                    stdout=subprocess.PIPE,
                    stdin=subprocess.DEVNULL,
                    text=True,
                ) as process:
                    assert process.stdout is not None
                    for line in process.stdout:
                        event = json.loads(line)
                        if "inference_start" in event:
                            event["sequence"] = seq
                        if "intent" in event:
                            converted = preview(robot, event["intent"])
                            log(preview=converted)
                            print(
                                "X1 preview:",
                                converted["status"],
                                event["intent"]["tool"],
                                flush=True,
                            )
                        else:
                            log(**event)
                            if "tool" in event:
                                print("Official tool:", event["tool"], flush=True)
                    if process.wait():
                        raise RuntimeError(
                            f"H20 episode failed; inspect {remote_subpath}"
                        )
            subprocess.run(
                [
                    "scp",
                    "-qr",
                    f"{host}:{remote_root}/{remote_subpath}/results",
                    str(run_dir / "official"),
                ],
                check=True,
            )
        except (KeyboardInterrupt, OperatorStop) as exc:
            log(stopped=str(exc) or "Operator interrupt")
            print("Session interrupted", flush=True)
            raise SystemExit(130)
        except Exception as exc:
            log(error=str(exc))
            raise
        finally:
            if robot is not None:
                robot.close()
            log(ended=True)


if __name__ == "__main__":
    main()
