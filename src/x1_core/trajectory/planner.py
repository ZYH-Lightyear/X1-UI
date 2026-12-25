"""Dual-arm trajectory planner converting Pose9 flange chunks to KSystem requests."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from x1_core.kinematics.grippers import ARM_NAMES, GripperMapper
from x1_core.kinematics.transforms import FrameMapper, relative_pose, require_finite_array
from x1_core.profile import RobotProfile


DEFAULT_TASK_IK_DOMAIN = "arm_only"


def _canonical_int_or_float(value: float) -> int | float:
    fval = float(value)
    return int(fval) if fval.is_integer() else fval


def compute_calibration_id(profile: RobotProfile) -> str:
    """Compute the deterministic 16-hex calibration binding ID for ``profile``."""
    binding = {
        "machine_id": profile.machine_id,
        "model_urdf_sha256": profile.model_urdf_sha256,
        "expected_model_digest": profile.expected_model_digest,
        "arms": {
            side: {
                "flange_frame": arm.flange_frame,
                "ee_frame": arm.ee_frame,
                "base_in_native_xyzw": [_canonical_int_or_float(v) for v in arm.base_in_native_xyzw],
                "flange_to_ee_xyzw": [float(v) for v in arm.flange_to_ee_xyzw],
            }
            for side, arm in profile.arms.items()
        },
        "grippers": {
            side: {
                "native_values": [_canonical_int_or_float(v) for v in grip.native_values],
                "openings": [_canonical_int_or_float(v) for v in grip.openings],
                "unit": grip.unit,
            }
            for side, grip in profile.grippers.items()
        },
        "camera_pairs": profile.cameras.pairs,
    }
    digest = hashlib.sha256(json.dumps(binding, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return f"{profile.machine_id}-{digest}"


def build_dual_trajectory_preview(
    body: Mapping[str, Any],
    profile: RobotProfile,
    robot_info: Mapping[str, Any],
    *,
    frame_mappers: Mapping[str, FrameMapper] | None = None,
    gripper_mappers: Mapping[str, GripperMapper] | None = None,
    ik_domain: str = DEFAULT_TASK_IK_DOMAIN,
) -> dict[str, Any]:
    """Convert dual-arm Pose9 flange trajectories into a KSystem ``DualFollowXquatTrajectoryReq``."""
    required_keys = {"left_arm", "right_arm", "left_gripper", "right_gripper"}
    if not isinstance(body, Mapping) or set(body) != required_keys:
        raise ValueError("Expected four synchronized action arrays")
    n = len(body["left_arm"])
    if not (1 <= n <= profile.motion.max_rows):
        raise ValueError("Invalid action row count")

    params: dict[str, Any] = {}
    report: dict[str, Any] = {}
    policy = profile.gripper_command_policy

    for arm_id, side in enumerate(ARM_NAMES):
        rows = require_finite_array(body[f"{side}_arm"], (n, 9))
        grips = require_finite_array(body[f"{side}_gripper"], (n, 1))
        mapping = frame_mappers[side] if frame_mappers is not None else FrameMapper(profile.arms[side])
        gm = gripper_mappers[side] if gripper_mappers is not None else GripperMapper(profile.grippers[side])

        goals = [mapping.target(row) for row in rows]
        current = list(robot_info["arms"][arm_id]["ee_xquat_in_base"])
        xyz = np.array([p[:3] for p in goals], dtype=float)
        delta = xyz - np.array(current[:3], dtype=float)
        current_rot_inv = Rotation.from_quat(current[3:]).inv()
        angles = [float((current_rot_inv * Rotation.from_quat(p[3:])).magnitude()) for p in goals]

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

        arm_base_pose = robot_info["arm_base_xquat_in_base"]
        params[f"xquats_{arm_id}"] = [relative_pose(arm_base_pose, p) for p in goals]
        gpos = [gm.command_to_native(float(g[0]), policy=policy) for g in grips]
        params[f"gpos_{arm_id}"] = gpos
        report[side]["native_gripper_start_end"] = [gpos[0], gpos[-1]]

        for extra in ("rotation_weights", "q_ref", "force_threshold"):
            params[f"{extra}_{arm_id}"] = []

    params.update(
        segment_durations_s=[1.0 / float(profile.motion.control_hz)] * n,
        position_frame="arm_base_link",
        orientation_frame="arm_base_link",
        ik_domain=ik_domain,
        motion_planning=True,
        interpolation="linear",
        execution_policy="enqueue",
        completion_policy="settled",
    )
    return {
        "rows": n,
        "arms": report,
        "native_request": {"DualFollowXquatTrajectoryReq": params},
    }


class DualTrajectoryPlanner:
    """Profile-driven dual-arm trajectory planner delegating IK/collision checks to KSystem."""

    def __init__(
        self,
        profile: RobotProfile,
        *,
        ik_domain: str = DEFAULT_TASK_IK_DOMAIN,
    ) -> None:
        self.profile = profile
        self.ik_domain = ik_domain
        self.frame_mappers = {side: FrameMapper(profile.arms[side]) for side in ARM_NAMES}
        self.gripper_mappers = {side: GripperMapper(profile.grippers[side]) for side in ARM_NAMES}
        self.calibration_id = compute_calibration_id(profile)

    def build_chunk(
        self,
        body: Mapping[str, Any],
        robot_info: Mapping[str, Any],
    ) -> dict[str, Any]:
        return build_dual_trajectory_preview(
            body,
            self.profile,
            robot_info,
            frame_mappers=self.frame_mappers,
            gripper_mappers=self.gripper_mappers,
            ik_domain=self.ik_domain,
        )
