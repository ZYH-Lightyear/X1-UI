"""Local MuJoCo episode runner. Never connects to physical X1 controllers."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

from apps.sim_mujoco.artifacts import finish, score, snapshot
from apps.sim_mujoco.paths import HERE, resolve_sim_paths, resolve_sim_profile
from apps.sim_mujoco.request_images import index_requests
from apps.sim_mujoco.request_images import save as save_images
from apps.sim_mujoco.world import X1Sim
from x1_core.backend.rpc import dispatch_step_rpc
from x1_core.profile import ENV_ROBOT
from x1_core.services import ServiceConfig, load_services_config


def _build_h20_remote_prefix(services: ServiceConfig) -> tuple[str, str, str]:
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


def run(
    sim: X1Sim,
    run_dir: Path,
    task: str,
    mode: str,
    script: str | Path | None = None,
    *,
    services: ServiceConfig | None = None,
) -> None:
    resolved_services = services if services is not None else load_services_config()
    folder = run_dir / "initial"
    snapshot(sim, folder, task)
    if mode == "scene":
        return
    for name in ("remote_session.py", "stack.kernel", "request_images.py"):
        shutil.copyfile(HERE / name, folder / name)
    if script:
        shutil.copyfile(script, folder / "stack.kernel")
        mode = "script"

    host, remote_root, remote_prefix = _build_h20_remote_prefix(resolved_services)
    remote_subpath = f"runs/x1/{run_dir.name}"
    env = os.environ.copy()

    if mode in ("check", "script"):
        runtime = (
            resolved_services.riemann_source
            / "policy"
            / "Riemann-RUA"
            / "runtime"
            / "src"
        )
        py_paths = [
            str(runtime),
            str(resolved_services.repo_root),
            str(resolved_services.repo_root / "src"),
        ]
        if env.get("PYTHONPATH"):
            py_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(py_paths)
        command = [sys.executable, "-Bu", str(folder / "remote_session.py"), mode]
    else:
        staging = run_dir / "upload"
        staging.mkdir()
        for name in (
            "head.png",
            "left_wrist.png",
            "right_wrist.png",
            "observation.json",
            "head_mm.npy",
            "stack.kernel",
            "remote_session.py",
            "request_images.py",
        ):
            os.link(folder / name, staging / name)
        subprocess.run(
            [
                "scp",
                "-C",
                "-qoBatchMode=yes",
                "-r",
                str(staging),
                f"{host}:{remote_root}/{remote_subpath}",
            ],
            check=True,
        )
        cmd = f"{remote_prefix}{remote_subpath}/remote_session.py {mode}"
        command = ["ssh", "-C", "-T", "-o", "BatchMode=yes", host, cmd]

    def log(**event: Any) -> None:
        with (run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
            print(
                json.dumps(
                    dict(event, time=time.time(), sim_s=sim.d.time),
                    ensure_ascii=False,
                ),
                file=stream,
            )
        summary = {
            k: ("received" if k == "inference" else v) for k, v in event.items()
        }
        print(str(summary)[:350], flush=True)

    log(task=task, mode=mode)
    with subprocess.Popen(
        command, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as process:
        try:
            assert process.stdout is not None and process.stdin is not None
            for line in process.stdout:
                event = json.loads(line)
                if "model_images" in event:
                    save_images(run_dir, event["model_images"])
                    continue
                if "x1_rpc" not in event:
                    log(**event)
                    continue
                call = event["x1_rpc"]
                if call["op"] == "observe":
                    sim.advance(0.04 * int(call.get("steps", 1)))
                feedback = dispatch_step_rpc(sim, call, live=True, log=log)
                step_folder = run_dir / f"step-{call['id']:03d}"
                snapshot(sim, step_folder, task)
                if call["op"] == "goto":
                    req, out = sim.history[-1]
                    (step_folder / "packet.json").write_text(
                        json.dumps({"XquatMoveReq": sim.packet}), encoding="utf-8"
                    )
                    (step_folder / "request.json").write_text(
                        json.dumps(req), encoding="utf-8"
                    )
                    (step_folder / "plan.json").write_text(
                        json.dumps(out), encoding="utf-8"
                    )
                obs = json.loads(
                    (step_folder / "observation.json").read_text(encoding="utf-8")
                )
                files = {
                    f: base64.b64encode((step_folder / f).read_bytes()).decode("ascii")
                    for f in [
                        "head_mm.npy",
                        *(f"{k}.png" for k in obs["cameras"]),
                    ]
                }
                msg = {
                    "id": call["id"],
                    "feedback": feedback,
                    "obs": obs,
                    "files": files,
                }
                process.stdin.write(json.dumps(msg, allow_nan=False) + "\n")
                process.stdin.flush()
            if process.wait():
                raise RuntimeError("H20 session failed")
        finally:
            if process.poll() is None:
                process.terminate()

    if mode == "model":
        subprocess.run(
            [
                "scp",
                "-qr",
                f"{host}:{remote_root}/{remote_subpath}/results",
                str(run_dir / "official"),
            ],
            check=True,
        )
        index_requests(run_dir)
    result = score(sim)
    log(**result)
    if mode.endswith("check") and not result["stacked"]:
        raise RuntimeError("red did not settle on blue")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["scene", "check", "h20-check", "model"])
    parser.add_argument(
        "task", nargs="?", default="Stack the red block on the blue block."
    )
    parser.add_argument(
        "--robot",
        default=os.environ.get(ENV_ROBOT, "x1_311_v3"),
        help="Robot profile ID or JSON path",
    )
    parser.add_argument(
        "--script",
        help="Local RUA Kernel file instead of the red-on-blue regression",
    )
    parser.add_argument(
        "--start-action",
        type=int,
        choices=range(151, 160),
        help="Replay a specific archived planning and dispatch boundary on the first goto",
    )
    args = parser.parse_args()
    if args.script and args.mode != "check":
        parser.error("--script is for the local check only")
    profile = resolve_sim_profile(args.robot)
    services = load_services_config()
    paths = resolve_sim_paths(profile=profile, services=services)
    folder = paths.runs_dir / datetime.now().strftime(
        f"sim-{args.mode}-%Y%m%d-%H%M%S-%f"
    )
    print(folder, flush=True)
    sim = X1Sim(args.start_action, profile=profile, services=services)
    try:
        run(sim, folder, args.task, args.mode, args.script, services=services)
    except KeyboardInterrupt:
        print("Simulation stopped.")
        raise SystemExit(130)
    finally:
        finish(sim, folder)


if __name__ == "__main__":
    main()
