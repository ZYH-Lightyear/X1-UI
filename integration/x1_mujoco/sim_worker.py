"""One isolated simulator per episode. JSON lines on stdin/stdout, files for RGB-D."""

import json
import os
from layout import LAYOUTS
import sys
from pathlib import Path
import time

from world import X1Sim
from cameras import from_pose, WORLD_FROM_BASE
from x1_codec import EE_GRASP
from artifacts import snapshot, score, finish


def step(sim, action):
    op = action["op"]
    if op == "observe":
        sim.advance(action.get("seconds", 0.0))
        return {}
    if op == "move":
        goal = WORLD_FROM_BASE @ from_pose(action["base_T_ee"]) @ EE_GRASP
        return vars(sim.move_pose(action["arm"], goal, action.get("opening")))
    if op == "gripper":
        return vars(sim.gripper(action["arm"], action["opening"]))
    raise ValueError(op)


def serve(folder):
    config = json.loads(sys.stdin.readline())
    task = config["instruction"]
    variant = os.environ.get("X1_SIM_LAYOUT")
    layout = LAYOUTS[variant] if variant else None
    sim = X1Sim(config.get("start_action"), layout=layout)
    if layout:
        (folder / "layout.json").write_text(json.dumps(layout, indent=2))

    def publish(path, result):
        snapshot(sim, path, task)
        print(
            json.dumps(dict(frame=path.name, sim_s=sim.d.time, result=result)),
            flush=True,
        )

    try:
        publish(folder / "initial", {})
        for i, line in enumerate(sys.stdin, 1):
            a = json.loads(line)
            if a["op"] == "finish":
                print(json.dumps(dict(sim_s=sim.d.time, **score(sim))), flush=True)
                break
            t = time.monotonic()
            result = step(sim, a)
            path = folder / f"step-{i:03d}"
            path.mkdir()
            (path / "action.json").write_text(
                json.dumps(dict(action=a, duration=time.monotonic() - t))
            )
            if a["op"] == "move":
                req, plan = sim.history[-1]
                for name, obj in (
                    ("packet", {"XquatMoveReq": sim.packet}),
                    ("request", req),
                    ("plan", plan),
                ):
                    (path / (name + ".json")).write_text(json.dumps(obj))
                result.pop("report", None)
            publish(path, result)
    finally:
        finish(sim, folder)


if __name__ == "__main__":
    serve(Path(sys.argv[1]).resolve())
