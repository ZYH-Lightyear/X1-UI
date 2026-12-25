"""H20 (or local) RUA launcher. The policy interpreter does not import MuJoCo."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS

from sim_client import HERE, Simulator
from request_images import collect, save

sys.path.insert(0, str(HERE.parent / "x1_riemann"))
from rua_adapter import SimSession
from riemann_rua.core.runtime.kernel import Kernel


def episode(sim, args):
    directory = sim.run
    seen = set()
    lock = threading.Lock()

    def log(**event):
        with lock, (directory / "events.jsonl").open("a") as output:
            event.setdefault("time", time.time())
            event["sim_s"] = sim.time
            print(json.dumps(event, ensure_ascii=False), file=output)
            print(str(event)[:260], flush=True)

    def capture(event):
        log(**event)
        if "inference_start" in event:
            path = next(
                (directory / "initial").glob(
                    f"results/*/model/attempt-{event['inference_start']:06d}/request.raw.json"
                ),
                None,
            )
            if path:
                save(directory, collect(path, seen))

    log(task=args.task, mode=args.mode)
    session = SimSession(sim, log)
    if args.mode == "model":
        import yaml
        from official_events import watch
        from riemann_rua.harness.config import HarnessSettings
        from riemann_rua.harness.episode import HarnessEpisode

        cfg = yaml.safe_load(Path("policy/Riemann-RUA/deploy.yml").read_text())
        done = threading.Event()
        monitor = threading.Thread(target=watch, args=(session.folder, done, capture))
        monitor.start()
        try:
            harness = HarnessEpisode(
                session,
                HarnessSettings.from_config(cfg),
                session.folder / "results",
                model_config=cfg,
            )
            harness.run()
            if harness.errors:
                raise RuntimeError(harness.errors)
        finally:
            done.set()
            monitor.join()
            for file in sorted(
                session.folder.glob("results/*/model/attempt-*/request.raw.json")
            ):
                save(directory, collect(file, seen))
    else:
        session.open(
            None, NS(event=lambda *a: None, state=lambda *a: None), lambda *a: None
        )
        kernel = Kernel(directory / "check", session.dispatch)
        try:
            result = kernel.run(args.script.read_text())
            log(kernel=str(result.output), error=str(result.error))
            if result.error or result.stopped:
                raise RuntimeError(result.error or "Kernel stopped")
        finally:
            kernel.close()
    outcome = sim.call(op="finish")
    outcome.pop("sim_s")
    log(**outcome)
    if (
        args.mode == "check"
        and args.script == HERE / "stack.kernel"
        and not outcome["stacked"]
    ):
        raise RuntimeError("Stacking check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "model"])
    parser.add_argument(
        "task", nargs="?", default="Stack the red block on the blue block."
    )
    parser.add_argument("--script", type=Path, default=HERE / "stack.kernel")
    parser.add_argument("--start-action", type=int, choices=range(151, 160))
    args = parser.parse_args()
    mode = (
        "h20-check"
        if args.mode == "check" and sys.platform.startswith("linux")
        else args.mode
    )
    run = HERE / "runs" / datetime.now().strftime(f"sim-{mode}-%Y%m%d-%H%M%S-%f")
    print(run, flush=True)
    with Simulator(run, args.task, args.start_action) as sim:
        episode(sim, args)
