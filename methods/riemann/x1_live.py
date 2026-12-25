"""H20 remote live session side of the official Riemann-RUA X1 loop."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import yaml

try:
    import riemann_rua  # noqa: F401
except ImportError:
    from x1_core.services import activate_third_party_source

    activate_third_party_source("riemann", "policy/Riemann-RUA/runtime/src")

from riemann_rua.adapters.robodojo.clean.driver import check_arm, parse_opening
from riemann_rua.adapters.robodojo.clean.host import _num, point_of
from riemann_rua.core.runtime.kernel import CallFailed, Kernel, Stop
from riemann_rua.harness.config import HarnessSettings
from riemann_rua.harness.episode import HarnessEpisode
from riemann_rua.robot import results as R
from riemann_rua.robot.geometry import (
    angle_between,
    angles_of,
    display_angles,
    rotation_of,
)

try:
    from methods.riemann.official_events import watch
    from methods.riemann.x1_io import X1Host, X1Observation
except ImportError:  # Standalone H20 execution inside runs/x1/
    from official_events import watch  # type: ignore[no-redef]
    from x1_io import X1Host, X1Observation  # type: ignore[no-redef]


class LiveHost(X1Host):
    def _command(self, op: str, arm: str, **params: Any) -> dict[str, Any]:
        result = self.exchange(op, arm=arm, **params)
        if result["executed"] is False:
            raise CallFailed(
                "NotExecuted",
                "Command not executed. Check the current pose and revise the target.",
            )
        if not result["ok"] or (
            result["reached"] is False
            and not (
                op == "gripper"
                and params["opening"] == 0
                and self.grasped[arm]
            )
        ):
            raise CallFailed(
                "Blocked",
                "Command did not finish at the target. Check state and look again.",
            )
        return result

    def _goto(
        self,
        arm: str,
        xyz: Any = None,
        *,
        by: Any = None,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        grip: Any = None,
        path: str = "auto",
        dry_run: bool = False,
        contact: bool = False,
        gentle: bool = False,
    ) -> Any:
        arm = check_arm(arm)
        if dry_run or path not in ("auto", "line"):
            raise CallFailed(
                "NotExecuted",
                "X1 supports line or auto only. No IK preview is available.",
            )
        pose = self.driver.grasp_pose(arm)
        goal = pose[:3, 3].copy() if xyz is None else point_of(xyz)
        if by is not None:
            goal = goal + point_of(by)
        old = self.driver.asked[arm] or angles_of(pose[:3, :3])
        angles = tuple(
            a if b is None else _num(b, name)
            for a, b, name in zip(
                old, (pitch, yaw, roll), ("pitch", "yaw", "roll")
            )
        )
        opening = None if grip is None else parse_opening(grip)
        result = self._command(
            "goto", arm, xyz=goal.tolist(), angles=angles, grip=opening
        )
        self.driver.asked[arm] = angles
        if opening is not None:
            self.driver.grip_goal[arm] = opening
        now = self.driver.grasp_pose(arm)
        return R.Move(
            arm,
            reached=result["reached"],
            moved=result["executed"],
            target=tuple(goal.tolist()),
            target_angles=angles,
            at=tuple(now[:3, 3].tolist()),
            angles=display_angles(now[:3, :3]),
            err_mm=float(1000.0 * np.linalg.norm(goal - now[:3, 3])),
            err_deg=math.degrees(
                angle_between(now[:3, :3], rotation_of(*angles))
            ),
            steps=1,
            path="line",
        )

    def _gripper(self, arm: str, opening: Any) -> Any:
        arm, goal = check_arm(arm), parse_opening(opening)
        self._command("gripper", arm, opening=goal)
        self.driver.grip_goal[arm] = goal
        return R.Grip(
            arm,
            opening=self.snap.arms[arm].gripper,
            width_m=math.nan,
            holding=self.grasped[arm],
            steps=1,
            goal=goal,
            notes=["X1 reports normalized opening only. Physical width unavailable."],
        )

    def _home(self, arm: str = "both") -> Any:
        offsets = {}
        targets = (
            self.rig.arms
            if arm in ("both", "all", None)
            else [check_arm(arm)]
        )
        for name in targets:
            start = self.driver.start_pose[name]
            p, y, r = angles_of(start[:3, :3])
            self._goto(name, start[:3, 3], pitch=p, yaw=y, roll=r)
            dist, turn = self.driver.home_offset(name)
            offsets[name] = (1000.0 * dist, turn)
        return R.Homing(arms=offsets, steps=len(offsets))

    def _wait(self, n: int = 1) -> Any:
        n = int(n)
        if not (1 <= n <= 200):
            raise CallFailed("ValueError", "wait(n): n must be in 1..200")
        time.sleep(n * self.rig.step_s)
        self.exchange("observe", steps=n)
        return R.Waited(steps=n, step_s=self.rig.step_s)


class LiveSession(X1Observation):
    host_type = LiveHost

    def timing_note(self) -> str:
        return (
            "Live X1. The torso is fixed. Each command refreshes images, depth and arm state. "
            "Use look to see the latest observation, wait to resample. Home and park return "
            "to episode start TCPs. Linear KSystem planning at half speed. No swing or IK "
            "preview. Contact and gentle do not change controller settings. Width unavailable."
        )

    def open(self, settings: Any, rec: Any, attach: Any) -> None:
        super().open(settings, rec, attach)
        self.host.carry = None
        self.host.exchange = self.exchange
        self.host.driver.holding = lambda arm: self.host.grasped[arm]

    def dispatch(self, name: str, args: Any, kwargs: Any) -> Any:
        return self.host.dispatch(name, args, kwargs)

    def exchange(self, op: str, **params: Any) -> dict[str, Any]:
        seq = self.host.snap.seq + 1
        try:
            emit({"x1_rpc": {"id": seq, "op": op, **params}})
            msg = json.loads(sys.stdin.readline())
            if msg["id"] != seq:
                raise ValueError("Mismatched acknowledgement")
            data = msg["obs"]

            def unpack(key: str) -> io.BytesIO:
                return io.BytesIO(
                    base64.b64decode(msg["files"][key], validate=True)
                )

            pictures = {
                k: np.asarray(Image.open(unpack(f"{k}.png")).convert("RGB"))
                for k in data["cameras"]
            }
            mm = np.load(unpack("head_mm.npy"), allow_pickle=False)
            self.host.driver.actions += params.get("steps", 1)
            self.install(data, pictures, mm, seq, self.host.driver.actions)
            return msg["feedback"]
        except Exception as exc:
            self.bridge.conclude({})
            raise Stop("X1 session closed, no replay.") from exc


output_lock = threading.Lock()


def emit(event: dict[str, Any]) -> None:
    with output_lock:
        print(json.dumps(event), file=sys.__stdout__, flush=True)


def main(folder: Path, check: bool) -> None:
    session = LiveSession(folder)
    if check:
        rec = SimpleNamespace(event=lambda *a: None, state=lambda *a: None)
        session.open(None, rec, lambda *a: None)
        kernel = Kernel(folder / "check", session.dispatch)
        try:
            result = kernel.run(
                "robot.wait(1)\n"
                "print(robot.state().left.at, robot.to_world('head', (320,240)))\n"
                "robot.look('head')"
            )
            if result.error or result.stopped:
                raise RuntimeError(result.error or "Session ended")
        finally:
            kernel.close()
        spot = session.dispatch("to_world", ("head", (320, 240)), {})
        state = session.dispatch("state", (), {})
        emit(
            {
                "link": {
                    "seq": session.host.snap.seq,
                    "kernel": result.output,
                    "cameras": list(session.host.snap.images),
                    "center_xyz": spot.xyz,
                    "arms": {k: v.at for k, v in state.arms.items()},
                }
            }
        )
        return
    done = threading.Event()
    reporter = threading.Thread(target=watch, args=(folder, done, emit))
    reporter.start()
    try:
        config = yaml.safe_load(
            Path("policy/Riemann-RUA/deploy.yml").read_text(encoding="utf-8")
        )
        episode = HarnessEpisode(
            session,
            HarnessSettings.from_config(config),
            folder / "results",
            model_config=config,
        )
        episode.run()
    finally:
        done.set()
        reporter.join()
    result_data = json.loads(
        (episode.rec.dir / "result.json").read_text(encoding="utf-8")
    )
    if result_data.get("finish"):
        emit({"finish": result_data["finish"]})
    if episode.errors:
        raise RuntimeError(episode.errors)


if __name__ == "__main__":
    sys.stdout = sys.stderr
    main(Path(sys.argv[1]).resolve(), "--check-link" in sys.argv)
