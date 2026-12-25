"""Local MuJoCo only. No physical X1 session, IP address or controller token."""

import argparse
import sys
import os
import base64
from datetime import datetime
import json
import subprocess
import shutil
import time

from world import X1Sim
from scene import HERE, ROOT
from artifacts import snapshot, score, finish
from live_link import dispatch
from request_images import index_requests, save as save_images
from run_task import HOST, REMOTE, PREFIX, PYTHON


def run(sim, run_dir, task, mode, script=None):
    folder = run_dir / "initial"
    snapshot(sim, folder, task)
    if mode == "scene":
        return
    for f in ("remote_session.py", "stack.kernel", "request_images.py"):
        shutil.copyfile(HERE / f, folder / f)
    if script:
        shutil.copyfile(script, folder / "stack.kernel")
        mode = "script"
    remote = "runs/x1/" + run_dir.name
    env = os.environ.copy()
    if mode in ("check", "script"):
        runtime = ROOT / "work/riemann-rua/repo/policy/Riemann-RUA/runtime/src"
        env["PYTHONPATH"] = os.pathsep.join(
            map(str, [runtime, HERE.parent / "x1_riemann"])
        )
        command = [sys.executable, "-Bu", str(folder / "remote_session.py"), mode]
    else:
        # Only transfer the RUA inputs and session entrypoint, not the raw preview frames.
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
                HOST + ":" + REMOTE + "/" + remote,
            ],
            check=True,
        )
        cmd = PREFIX + PYTHON + remote + "/remote_session.py " + mode
        command = ["ssh", "-C", "-T", "-o", "BatchMode=yes", HOST, cmd]

    def log(**event):
        with (run_dir / "events.jsonl").open("a") as stream:
            print(
                json.dumps(
                    dict(event, time=time.time(), sim_s=sim.d.time), ensure_ascii=False
                ),
                file=stream,
            )
        print(
            str({k: ("received" if k == "inference" else v) for k, v in event.items()})[
                :350
            ],
            flush=True,
        )

    log(task=task, mode=mode)
    with subprocess.Popen(
        command, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as process:
        try:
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
                    sim.advance(0.04 * call.get("steps", 1))
                feedback = dispatch(sim, call, True, log)
                folder = run_dir / f"step-{call['id']:03d}"
                snapshot(sim, folder, task)
                if call["op"] == "goto":
                    req, out = sim.history[-1]
                    (folder / "packet.json").write_text(
                        json.dumps({"XquatMoveReq": sim.packet})
                    )
                    (folder / "request.json").write_text(json.dumps(req))
                    (folder / "plan.json").write_text(json.dumps(out))
                obs = json.loads((folder / "observation.json").read_text())
                files = {
                    f: base64.b64encode((folder / f).read_bytes()).decode()
                    for f in ["head_mm.npy", *(k + ".png" for k in obs["cameras"])]
                }
                msg = dict(id=call["id"], feedback=feedback, obs=obs, files=files)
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
                HOST + ":" + REMOTE + "/" + remote + "/results",
                str(run_dir / "official"),
            ],
            check=True,
        )
        index_requests(run_dir)
    result = score(sim)
    log(**result)
    if mode.endswith("check") and not result["stacked"]:
        raise RuntimeError("red did not settle on blue")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["scene", "check", "h20-check", "model"])
    parser.add_argument(
        "task", nargs="?", default="Stack the red block on the blue block."
    )
    parser.add_argument(
        "--script", help="Local RUA Kernel file instead of the red-on-blue regression"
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
    folder = (
        HERE
        / "runs"
        / datetime.now().strftime("sim-" + args.mode + "-%Y%m%d-%H%M%S-%f")
    )
    print(folder, flush=True)
    sim = X1Sim(args.start_action)
    try:
        run(sim, folder, args.task, args.mode, args.script)
    except KeyboardInterrupt:
        print("Simulation stopped.")
        raise SystemExit(130)
    finally:
        finish(sim, folder)
