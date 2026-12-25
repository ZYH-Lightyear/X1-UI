"""Common dual-arm conversion. No controller writes."""

import json
from pathlib import Path

import jsonschema
import numpy as np
from scipy.spatial.transform import Rotation

from backend import Backend
from geometry import FrameMap, GripperMap, finite
from pose_frames import relative_pose


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


IK_DOMAIN = "arm_only"


def build_preview(body, config, info, *, frame_maps=None, grippers=None):
    if set(body) != {"left_arm", "right_arm", "left_gripper", "right_gripper"}:
        raise ValueError("Expected four synchronized action arrays")
    n = len(body["left_arm"])
    if not 1 <= n <= config["max_rows"]:
        raise ValueError("Invalid action row count")
    params = {}
    report = {}
    for arm, side in enumerate(("left", "right")):
        rows = finite(body[side + "_arm"], (n, 9))
        grips = finite(body[side + "_gripper"], (n, 1))
        mapping = frame_maps[side] if frame_maps else FrameMap(config["arms"][side])
        gm = grippers[side] if grippers else GripperMap(config["grippers"][side])
        goals = [mapping.target(row) for row in rows]
        current = info["arms"][arm]["ee_xquat_in_base"]
        xyz = np.array([p[:3] for p in goals])
        delta = xyz - np.array(current[:3])
        angles = [
            (Rotation.from_quat(current[3:]).inv() * Rotation.from_quat(p[3:])).magnitude() for p in goals
        ]
        report[side] = {
            "current_ee_base": current,
            "first_ee_base": goals[0],
            "last_ee_base": goals[-1],
            "delta_last_m": delta[-1].tolist(),
            "maximum_displacement_m": float(np.linalg.norm(delta, axis=1).max()),
            "maximum_rotation_deg": float(np.rad2deg(max(angles))),
            "target_xyz_min_m": xyz.min(axis=0).tolist(),
            "target_xyz_max_m": xyz.max(axis=0).tolist(),
            "gripper_start_end": [float(grips[0, 0]), float(grips[-1, 0])],
        }
        params["xquats_" + str(arm)] = [relative_pose(info["arm_base_xquat_in_base"], p) for p in goals]
        switch = config.get("task_gripper_command", {})
        if switch.get("mode") == "binary_close_biased":
            params["gpos_" + str(arm)] = [gm.switch_target(g[0], switch["open_threshold"]) for g in grips]
        else:
            params["gpos_" + str(arm)] = [gm.target(g[0]) for g in grips]
        report[side]["native_gripper_start_end"] = [
            params["gpos_" + str(arm)][0],
            params["gpos_" + str(arm)][-1],
        ]
        # Required wire fields with no RoboAPI counterpart. Inherit KSystem
        # settings without choosing a joint preference or per-axis limits.
        for field in ("rotation_weights", "q_ref", "force_threshold"):
            params[f"{field}_{arm}"] = []
    params.update(
        segment_durations_s=[1 / config["control_hz"]] * n,
        position_frame="arm_base_link",
        orientation_frame="arm_base_link",
        ik_domain=IK_DOMAIN,
        motion_planning=True,
        interpolation="linear",
        execution_policy="enqueue",
        completion_policy="settled",
    )
    return {
        "rows": n,
        "arms": report,
        "native_request": {"DualFollowXquatTrajectoryReq": params},
        "execution_enabled": False,
        "workspace_reviewed": False,
        "native_ik_executed": False,
        "scope": "candidate uses both arms and grippers; torso held; native IK has not run",
    }


class CalibratedBackend(Backend):
    motion_enabled = False

    def __init__(self, config, log_dir, profile):
        super().__init__(config, log_dir)
        self.profile = json.loads(Path(profile).read_text())
        if self.profile.get("verified") is not True or self.profile.get("robot_id") != self.calibration_id:
            raise ValueError("Official calibration missing or bound to a different Robot Client")
        self.schema = json.loads((ROOT / "work/ksystem-protocol-schema.txt").read_text())["methods"][
            "execute_manipulation"
        ]["params"]

        cls = jsonschema.validators.validator_for(self.schema)
        cls.check_schema(self.schema)
        self.validator = cls(self.schema)

    def build_chunk(self, body, data):
        chunk = build_preview(
            body, self.config, data["robot_info"], frame_maps=self.frame_maps, grippers=self.grippers
        )
        try:
            self.validator.validate(chunk["native_request"])
        except jsonschema.ValidationError as exc:
            raise ValueError(f"Invalid KSystem request at {exc.json_path}: {exc.validator}") from exc
        return chunk
