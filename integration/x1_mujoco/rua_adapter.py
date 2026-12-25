"""RUA-specific conversion only. All camera arrays stay on this node."""

import json
import numpy as np
from PIL import Image
from cameras import WORLD_FROM_BASE
from frames import grasp_goal, arm_base_goal
from x1_codec import EE_GRASP
from x1_live import LiveSession


def translate(op, args):
    if op == "observe":
        return dict(op=op, seconds=0.04 * args.get("steps", 1))
    if op == "gripper":
        return dict(op=op, arm=args["arm"], opening=args["opening"])
    if op != "goto":
        raise ValueError(op)
    goal = grasp_goal(args["xyz"], *args["angles"])
    xyz, quat = arm_base_goal(goal, WORLD_FROM_BASE.T, np.eye(4), EE_GRASP)
    return dict(
        op="move", arm=args["arm"], base_T_ee=xyz + quat, opening=args.get("grip")
    )


class SimSession(LiveSession):
    def __init__(self, sim, log):
        super().__init__(sim.run / "initial")
        self.sim, self.log = sim, log

    def timing_note(self):
        return super().timing_note().replace("Live X1.", "MuJoCo X1.")

    def exchange(self, op, **params):
        seq = self.host.snap.seq + 1
        if op != "observe":
            self.log(command=dict(id=seq, op=op, **params))
        result = self.sim.call(**translate(op, params))["result"]
        if op != "observe":
            self.log(action=dict(id=seq, **result))
        frame = self.sim.frame
        d = json.loads((frame / "observation.json").read_text())
        images = {
            k: np.asarray(Image.open(frame / (k + ".png")).convert("RGB"))
            for k in d["cameras"]
        }
        mm = np.load(frame / "head_mm.npy", allow_pickle=False)
        self.host.driver.actions += params.get("steps", 1)
        self.install(d, images, mm, seq, self.host.driver.actions)
        return result
