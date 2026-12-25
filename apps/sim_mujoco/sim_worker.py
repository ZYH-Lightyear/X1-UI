"""Isolated single-episode MuJoCo worker speaking JSON lines over stdin/stdout."""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from apps.sim_mujoco.artifacts import finish, score, snapshot
from apps.sim_mujoco.layout import LAYOUTS
from apps.sim_mujoco.world import X1Sim
from x1_core.kinematics.transforms import pose_to_matrix


def step(sim: X1Sim, action: Mapping[str, Any]) -> dict[str, Any]:
    op = action["op"]
    if op == "observe":
        sim.advance(float(action.get("seconds", 0.0)))
        return {}
    if op == "move":
        side = str(action["arm"])
        arm_cfg = sim.profile.arms[side]
        assert arm_cfg.ee_to_grasp is not None
        goal = (
            sim.world_from_base
            @ pose_to_matrix(action["base_T_ee"])
            @ arm_cfg.ee_to_grasp.as_matrix()
        )
        return vars(sim.move_pose(side, goal, action.get("opening")))
    if op == "gripper":
        return vars(sim.gripper(str(action["arm"]), float(action["opening"])))
    raise ValueError(f"Unsupported sim_worker op: {op!r}")


def serve(folder: Path) -> None:
    config = json.loads(sys.stdin.readline())
    task = config["instruction"]
    variant = os.environ.get("X1_SIM_LAYOUT")
    layout = LAYOUTS[variant] if variant else None
    sim = X1Sim(config.get("start_action"), layout=layout)
    if layout:
        (folder / "layout.json").write_text(
            json.dumps(layout, indent=2), encoding="utf-8"
        )

    def publish(path: Path, result: Mapping[str, Any]) -> None:
        snapshot(sim, path, task)
        print(
            json.dumps(
                {"frame": path.name, "sim_s": sim.d.time, "result": dict(result)}
            ),
            flush=True,
        )

    try:
        publish(folder / "initial", {})
        for idx, line in enumerate(sys.stdin, 1):
            action = json.loads(line)
            if action["op"] == "finish":
                print(
                    json.dumps({"sim_s": sim.d.time, **score(sim)}),
                    flush=True,
                )
                break
            started = time.monotonic()
            result = step(sim, action)
            path = folder / f"step-{idx:03d}"
            path.mkdir()
            (path / "action.json").write_text(
                json.dumps({"action": action, "duration": time.monotonic() - started}),
                encoding="utf-8",
            )
            if action["op"] == "move":
                req, plan = sim.history[-1]
                for name, obj in (
                    ("packet", {"XquatMoveReq": sim.packet}),
                    ("request", req),
                    ("plan", plan),
                ):
                    (path / f"{name}.json").write_text(
                        json.dumps(obj), encoding="utf-8"
                    )
                result.pop("report", None)
            publish(path, result)
    finally:
        finish(sim, folder)


if __name__ == "__main__":
    serve(Path(sys.argv[1]).resolve())
