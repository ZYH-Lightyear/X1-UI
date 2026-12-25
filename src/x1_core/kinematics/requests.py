"""KSystem Manipulation v1 request builders and workspace / trajectory delta validators.

Covers single-arm Cartesian moves (`XquatMoveReq`), discrete world/local steps,
table-grasp moves, dual-arm moves (`DualXquatMoveReq`), synchronized dual-arm
trajectories (`DualFollowXquatTrajectoryReq`), `GoHomeReq`, and `PresetWholeBodyMoveReq`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from x1_core.kinematics.grippers import (
    ARM_NAMES,
    GripperMapper,
    build_gripper_request,
    resolve_arm_id,
)
from x1_core.kinematics.transforms import (
    FrameMapper,
    grasp_goal_to_arm_base_xquat,
    pose_to_matrix,
    quat_mul,
    relative_pose,
    require_finite_array,
)
from x1_core.profile import MotionLimits, RobotProfile


def validate_workspace_point(
    xyz: Sequence[float],
    workspace_base_m: Sequence[Sequence[float]],
) -> None:
    """Verify ``xyz`` lies within ``[[x_min, x_max], [y_min, y_max], [z_min, z_max]]``."""
    pt = require_finite_array(xyz, (3,))
    bounds = require_finite_array(workspace_base_m, (3, 2))
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Invalid workspace bounds")
    if np.any(pt < bounds[:, 0]) or np.any(pt > bounds[:, 1]):
        raise ValueError("EE target outside base workspace")


def validate_pose_delta(
    prev_matrix: np.ndarray,
    next_matrix: np.ndarray,
    *,
    max_translation_m: float,
    max_rotation_rad: float,
    translation_error: str = "Discontinuous position target",
    rotation_error: str = "Discontinuous orientation target",
) -> None:
    """Verify SE(3) translation and rotation magnitudes between two 4x4 poses."""
    if float(np.linalg.norm(next_matrix[:3, 3] - prev_matrix[:3, 3])) > max_translation_m:
        raise ValueError(translation_error)
    rot_mag = float(
        Rotation.from_matrix(prev_matrix[:3, :3].T @ next_matrix[:3, :3]).magnitude()
    )
    if rot_mag > max_rotation_rad:
        raise ValueError(rotation_error)


def validate_trajectory_poses_in_base(
    ee_poses_in_base: Sequence[Sequence[float]],
    initial_ee_pose_in_base: Sequence[float],
    limits: MotionLimits,
    *,
    require_workspace: bool = True,
) -> None:
    """Validate workspace containment, per-row continuity, and cumulative block bounds."""
    if require_workspace and limits.workspace_base_m is None:
        raise ValueError("Workspace bounds required for trajectory safety validation")
    bounds = (
        require_finite_array(limits.workspace_base_m, (3, 2))
        if limits.workspace_base_m is not None
        else None
    )
    if bounds is not None and np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Invalid workspace bounds")

    prev = pose_to_matrix(initial_ee_pose_in_base)
    initial = prev.copy()
    for pose7 in ee_poses_in_base:
        curr = pose_to_matrix(pose7)
        if bounds is not None:
            if np.any(curr[:3, 3] < bounds[:, 0]) or np.any(curr[:3, 3] > bounds[:, 1]):
                raise ValueError("EE target outside base workspace")
        validate_pose_delta(
            prev,
            curr,
            max_translation_m=limits.max_row_translation_m,
            max_rotation_rad=limits.max_row_rotation_rad,
            translation_error="Discontinuous position target",
            rotation_error="Discontinuous orientation target",
        )
        validate_pose_delta(
            initial,
            curr,
            max_translation_m=limits.max_block_translation_m,
            max_rotation_rad=limits.max_block_rotation_rad,
            translation_error="Block displacement outside commissioning bound",
            rotation_error="Block rotation outside commissioning bound",
        )
        prev = curr


def build_xquat_move(
    arm: str | int,
    target_xyz: Sequence[float],
    target_quat_xyzw: Sequence[float],
    *,
    position_frame: str = "arm_base_link",
    orientation_frame: str = "arm_base_link",
    ik_domain: str = "arm_only",
    linear_velocity_mps: float | None = None,
    angular_velocity_rad_s: float | None = None,
    motion_planning: bool = True,
    interpolation: str = "linear",
    execution_policy: str = "enqueue",
    completion_policy: str = "settled",
    q_ref: Sequence[float] = (),
    gpos: Sequence[float] = (),
    rotation_weights: Sequence[float] = (),
    force_threshold: Sequence[float] = (),
    locked_joints: Sequence[int] | None = (),
) -> dict[str, Any]:
    """Build a schema-compliant single-arm ``XquatMoveReq``."""
    arm_id = resolve_arm_id(arm)
    xyz = require_finite_array(target_xyz, (3,)).tolist()
    quat = require_finite_array(target_quat_xyzw, (4,))
    if abs(float(np.linalg.norm(quat)) - 1.0) > 1e-3:
        raise ValueError("Expected unit XYZW target_quat")
    req: dict[str, Any] = {
        "arm_id": arm_id,
        "target_xyz": xyz,
        "target_quat": quat.tolist(),
        "position_frame": position_frame,
        "orientation_frame": orientation_frame,
        "ik_domain": ik_domain,
        "motion_planning": bool(motion_planning),
        "interpolation": interpolation,
        "execution_policy": execution_policy,
        "completion_policy": completion_policy,
        "gpos": [float(v) for v in gpos],
        "rotation_weights": [float(v) for v in rotation_weights],
        "force_threshold": [float(v) for v in force_threshold],
        "q_ref": [float(v) for v in q_ref],
    }
    if locked_joints is not None:
        req["locked_joints"] = [int(v) for v in locked_joints]
    if linear_velocity_mps is not None:
        req["linear_velocity_mps"] = float(linear_velocity_mps)
    if angular_velocity_rad_s is not None:
        req["angular_velocity_rad_s"] = float(angular_velocity_rad_s)
    return {"XquatMoveReq": req}


def validate_discrete_step(step: Mapping[str, Any]) -> None:
    """Validate discrete teleop step ``{arm, axis, amount, frame}`` (mm / deg / binary jaw)."""
    if not isinstance(step, Mapping) or set(step) != {"arm", "axis", "amount", "frame"}:
        raise ValueError("Expected one arm, axis and signed step")
    arm, axis, amount, frame = step["arm"], step["axis"], step["amount"], step["frame"]
    if frame not in ("world", "local") or arm not in ("left", "right") or type(amount) is not int:
        raise ValueError("Invalid arm or step")
    if axis in ("x", "y", "z") and 1 <= abs(amount) <= 100:
        return
    if axis in ("roll", "pitch", "yaw") and abs(amount) in (1, 5, 15):
        return
    if axis == "grip" and amount in (-1, 1):
        return
    raise ValueError("Unknown step")


def build_cartesian_step_request(
    step: Mapping[str, Any],
    robot_info: Mapping[str, Any],
    *,
    gripper_mapper: GripperMapper | None = None,
) -> dict[str, Any]:
    """Build ``XquatMoveReq`` or ``SetGripperReq`` for one discrete world/local Cartesian step."""
    validate_discrete_step(step)
    arm_id = int(step["arm"] == "right")
    axis, amount = step["axis"], step["amount"]
    if axis == "grip":
        return build_gripper_request(
            arm_id,
            1.0 if amount > 0 else 0.0,
            mapper=gripper_mapper,
            timeout_s=3.0,
            check=True,
        )
    feedback = robot_info["arms"][arm_id]
    ee = list(feedback["ee_xquat_in_base"])
    if axis in ("x", "y", "z"):
        offset = [0.0, 0.0, 0.0, 0.0]
        offset["xyz".index(axis)] = amount / 1000.0
        if step["frame"] == "local":
            x, y, z, w = ee[3:]
            offset = quat_mul(quat_mul(ee[3:], offset), [-x, -y, -z, w])
        ee[:3] = [p + d for p, d in zip(ee[:3], offset)]
    else:
        half = math.radians(amount) * 0.5
        delta = [0.0, 0.0, 0.0, math.cos(half)]
        delta[("roll", "pitch", "yaw").index(axis)] = math.sin(half)
        ee[3:] = (
            quat_mul(delta, ee[3:])
            if step["frame"] == "world"
            else quat_mul(ee[3:], delta)
        )
    goal = relative_pose(robot_info["arm_base_xquat_in_base"], ee)
    return build_xquat_move(
        arm_id,
        goal[:3],
        goal[3:],
        position_frame="arm_base_link",
        orientation_frame="arm_base_link",
        ik_domain="arm_only",
        motion_planning=True,
        interpolation="linear",
        execution_policy="enqueue",
        completion_policy="settled",
        q_ref=feedback["qpos"],
        locked_joints=(),
    )


def build_grasp_move_request(
    arm: str | int,
    table_T_grasp: np.ndarray,
    *,
    arm_base_in_base: np.ndarray,
    q_ref: Sequence[float],
    profile: RobotProfile,
    grip_opening: float | int | str | None = None,
) -> dict[str, Any]:
    """Build ``XquatMoveReq`` from a ``table_T_grasp`` goal using ``profile``'s grasp TCP & velocity limits."""
    arm_id = resolve_arm_id(arm)
    side = ARM_NAMES[arm_id]
    arm_cfg = profile.arms[side]
    if arm_cfg.ee_to_grasp is None:
        raise ValueError(f"Profile {profile.profile_id!r} arm {side!r} has no ee_to_grasp transform")
    xyz, quat = grasp_goal_to_arm_base_xquat(
        table_T_grasp,
        base_T_table=profile.table.base_T_table(),
        base_T_arm_base=arm_base_in_base,
        ee_T_grasp=arm_cfg.ee_to_grasp.as_matrix(),
    )
    gpos: list[float] = []
    if grip_opening is not None:
        mapper = GripperMapper(profile.grippers[side])
        grip_req = build_gripper_request(arm_id, grip_opening, mapper=mapper)
        gpos = [grip_req["SetGripperReq"]["angle"]]
    return build_xquat_move(
        arm_id,
        xyz,
        quat,
        position_frame="arm_base_link",
        orientation_frame="arm_base_link",
        ik_domain="arm_only",
        linear_velocity_mps=profile.motion.linear_velocity_mps,
        angular_velocity_rad_s=profile.motion.angular_velocity_rad_s,
        motion_planning=True,
        interpolation="linear",
        execution_policy="enqueue",
        completion_policy="settled",
        q_ref=q_ref,
        gpos=gpos,
        locked_joints=(),
    )


def build_dual_xquat_move(
    left_xyz: Sequence[float],
    left_quat_xyzw: Sequence[float],
    right_xyz: Sequence[float],
    right_quat_xyzw: Sequence[float],
    *,
    position_frame: str = "base_link",
    orientation_frame: str = "base_link",
    ik_domain: str = "auto",
    linear_velocity_mps: float | None = None,
    angular_velocity_rad_s: float | None = None,
    motion_planning: bool = True,
    completion_policy: str = "settled",
    execution_policy: str = "enqueue",
    left_q_ref: Sequence[float] = (),
    right_q_ref: Sequence[float] = (),
    left_gpos: Sequence[float] = (),
    right_gpos: Sequence[float] = (),
) -> dict[str, Any]:
    """Build a synchronized dual-arm ``DualXquatMoveReq``."""
    l_xyz = require_finite_array(left_xyz, (3,)).tolist()
    r_xyz = require_finite_array(right_xyz, (3,)).tolist()
    l_q = require_finite_array(left_quat_xyzw, (4,))
    r_q = require_finite_array(right_quat_xyzw, (4,))
    if abs(float(np.linalg.norm(l_q)) - 1.0) > 1e-3 or abs(float(np.linalg.norm(r_q)) - 1.0) > 1e-3:
        raise ValueError("Expected unit XYZW target quaternions")
    req: dict[str, Any] = {
        "position_frame": position_frame,
        "orientation_frame": orientation_frame,
        "ik_domain": ik_domain,
        "motion_planning": bool(motion_planning),
        "completion_policy": completion_policy,
        "execution_policy": execution_policy,
        "target_xyz_0": l_xyz,
        "target_quat_0": l_q.tolist(),
        "gpos_0": [float(v) for v in left_gpos],
        "rotation_weights_0": [],
        "q_ref_0": [float(v) for v in left_q_ref],
        "force_threshold_0": [],
        "target_xyz_1": r_xyz,
        "target_quat_1": r_q.tolist(),
        "gpos_1": [float(v) for v in right_gpos],
        "rotation_weights_1": [],
        "q_ref_1": [float(v) for v in right_q_ref],
        "force_threshold_1": [],
    }
    if linear_velocity_mps is not None:
        req["linear_velocity_mps"] = float(linear_velocity_mps)
    if angular_velocity_rad_s is not None:
        req["angular_velocity_rad_s"] = float(angular_velocity_rad_s)
    return {"DualXquatMoveReq": req}


def build_dual_trajectory(
    body: Mapping[str, Any],
    profile: RobotProfile,
    robot_info: Mapping[str, Any],
    *,
    position_frame: str = "arm_base_link",
    ik_domain: str = "arm_only",
    enforce_safety_bounds: bool = False,
    include_velocities: bool = False,
    use_command_policy: bool = True,
) -> dict[str, Any]:
    """Convert synchronized ``{left_arm, right_arm, left_gripper, right_gripper}`` Pose9 blocks
    into a KSystem ``DualFollowXquatTrajectoryReq``.

    Supports both ``arm_base_link`` / ``arm_only`` trajectories (RoboAPI / Ora preview & execution)
    and ``base_link`` / ``auto`` commissioned trajectories with strict workspace & row/block delta
    safety validation.
    """
    required_keys = {"left_arm", "right_arm", "left_gripper", "right_gripper"}
    if not isinstance(body, Mapping) or set(body) != required_keys:
        raise ValueError("Expected exactly four synchronized action arrays")
    if position_frame not in ("arm_base_link", "base_link"):
        raise ValueError(f"Unsupported trajectory position_frame: {position_frame!r}")

    count = len(body["left_arm"])
    if not (1 <= count <= profile.motion.max_rows):
        raise ValueError("Action block length outside bounds")
    fps = float(profile.motion.control_hz)
    if not (0.0 < fps <= 100.0):
        raise ValueError("Invalid control_hz")

    params: dict[str, Any] = {}
    for arm_id, side in enumerate(ARM_NAMES):
        rows = require_finite_array(body[f"{side}_arm"], (count, 9))
        grips = require_finite_array(body[f"{side}_gripper"], (count, 1))
        frame_mapper = FrameMapper(profile.arms[side])
        gripper_mapper = GripperMapper(profile.grippers[side])

        goals_in_base = [frame_mapper.target(row) for row in rows]
        if enforce_safety_bounds:
            validate_trajectory_poses_in_base(
                goals_in_base,
                robot_info["arms"][arm_id]["ee_xquat_in_base"],
                profile.motion,
                require_workspace=True,
            )

        if position_frame == "arm_base_link":
            arm_base_pose = robot_info["arm_base_xquat_in_base"]
            xquats = [relative_pose(arm_base_pose, goal) for goal in goals_in_base]
        else:
            xquats = goals_in_base

        policy = profile.gripper_command_policy if use_command_policy else None
        gpos = [gripper_mapper.command_to_native(float(g[0]), policy=policy) for g in grips]

        params[f"xquats_{arm_id}"] = xquats
        params[f"gpos_{arm_id}"] = gpos
        for extra in ("rotation_weights", "q_ref", "force_threshold"):
            params[f"{extra}_{arm_id}"] = []

    params.update(
        segment_durations_s=[1.0 / fps] * count,
        position_frame=position_frame,
        orientation_frame=position_frame,
        ik_domain=ik_domain,
        motion_planning=True,
        interpolation="linear",
        execution_policy="enqueue",
        completion_policy="settled",
    )
    if include_velocities:
        params["linear_velocity_mps"] = float(profile.motion.linear_velocity_mps)
        params["angular_velocity_rad_s"] = float(profile.motion.angular_velocity_rad_s)
    return {"DualFollowXquatTrajectoryReq": params}


def build_go_home(
    arm: str | int,
    *,
    mode: str | None = None,
    motion_planning: bool | None = None,
    execution_policy: str = "replace",
) -> dict[str, Any]:
    """Build a single-arm ``GoHomeReq``."""
    return {
        "GoHomeReq": {
            "arm_id": resolve_arm_id(arm),
            "mode": mode,
            "motion_planning": motion_planning,
            "execution_policy": execution_policy,
        }
    }


def build_preset_whole_body(
    preset: str,
    *,
    speed_scale: float = 0.1,
    mode: str | None = None,
    motion_planning: bool = True,
    execution_policy: str = "replace",
) -> dict[str, Any]:
    """Build a ``PresetWholeBodyMoveReq`` (e.g. ``'standing'`` or ``'home'``)."""
    if not isinstance(preset, str) or not preset.strip():
        raise ValueError("Preset name must be a non-empty string")
    scale = float(speed_scale)
    if not math.isfinite(scale) or not (0.0 < scale <= 1.0):
        raise ValueError("speed_scale must lie within (0, 1]")
    return {
        "PresetWholeBodyMoveReq": {
            "preset": preset.strip(),
            "speed_scale": scale,
            "mode": mode,
            "motion_planning": bool(motion_planning),
            "execution_policy": execution_policy,
        }
    }
