"""Translate X1 ``arm_base_link`` commands into KSystem's offline planning protocol."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import json
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from apps.sim_mujoco.paths import resolve_sim_paths, resolve_sim_profile
from x1_core.kinematics.grippers import ARM_NAMES, GripperMapper, resolve_arm_id
from x1_core.kinematics.requests import build_grasp_move_request
from x1_core.kinematics.transforms import (
    KinematicChain,
    arm_base_in_base,
    grasp_pose_in_table,
    pose_to_matrix,
)
from x1_core.profile import RobotProfile
from x1_core.services import ServiceConfig


def capture(
    number: int,
    *,
    profile: RobotProfile | None = None,
    services: ServiceConfig | None = None,
) -> dict[str, Any]:
    paths = resolve_sim_paths(profile=profile, services=services)
    return json.loads(
        (paths.offline_dir / "req" / f"{number}.json").read_text(encoding="utf-8")
    )


def _from_archive(
    events_path: Any,
    number: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    commands: dict[Any, dict[str, Any]] = {}
    with events_path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if "command" in event:
                cmd = event["command"]
                commands[cmd["id"]] = cmd
            action = event.get("action")
            if action and int(action["receipt"]["action_id"]) == number:
                cmd = commands[action["id"]]
                pkt = action["request"]["XquatMoveReq"]
                return cmd, pkt
    raise ValueError(f"No dispatch for {number}")


def recorded_dispatch(
    number: int,
    *,
    profile: RobotProfile | None = None,
    services: ServiceConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Reconstruct dispatch-time ``base_T_arm_base`` independently of the planning snapshot."""
    resolved_profile = resolve_sim_profile(profile)
    paths = resolve_sim_paths(profile=resolved_profile, services=services)
    events_file = paths.archived_run_dir / "events.jsonl"
    if events_file.is_file():
        cmd, pkt = _from_archive(events_file, number)
    else:
        row = json.loads(paths.alignment_path.read_text(encoding="utf-8"))["dispatch"][
            str(number)
        ]
        cmd, pkt = row["command"], row["packet"]
    side = str(cmd["arm"])
    arm_cfg = resolved_profile.arms[side]
    if arm_cfg.ee_to_grasp is None:
        raise ValueError(f"Profile {resolved_profile.profile_id!r} arm {side!r} missing ee_to_grasp")
    local = pose_to_matrix([*pkt["target_xyz"], *pkt["target_quat"]])
    goal = grasp_pose_in_table(cmd["xyz"], *cmd["angles"])
    base_T_arm = (
        resolved_profile.table.base_T_table()
        @ goal
        @ np.linalg.inv(arm_cfg.ee_to_grasp.as_matrix())
        @ np.linalg.inv(local)
    )
    return base_T_arm, cmd, pkt


def request_for(
    template: Mapping[str, Any],
    obs: Mapping[str, Any],
    arm: str,
    goal: np.ndarray,
    grip: float | None,
    first: bool,
    dispatch_base: np.ndarray | None,
    sequence: int,
    time_s: float,
    *,
    profile: RobotProfile | None = None,
    chain: KinematicChain | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved_profile = resolve_sim_profile(profile)
    resolved_chain = (
        chain if chain is not None else KinematicChain.from_profile(resolved_profile)
    )
    req = deepcopy(dict(template))
    snap, task = req["snapshot"], req["task"]
    idx = resolve_arm_id(arm)
    side = ARM_NAMES[idx]
    q = obs["joints"]

    arm_indices = (
        resolved_chain.left_arm_indices
        if side == "left"
        else resolved_chain.right_arm_indices
    )
    ref = (
        task["arms"][idx]["reference_posture"]
        if first
        else [float(q[i]) for i in arm_indices]
    )
    snap["body"]["position"] = list(q[16:21])
    if not first:
        snap["sequence"] += sequence
        snap["monotonic_time_s"] += time_s
        for part in [snap["body"], *snap["arms"]]:
            for field in ("velocity", "acceleration"):
                part[field] = [0.0] * len(part["position"])
        snap["gripper_opening_percent"] = [q[7], q[15]]

    planning_base = arm_base_in_base(q, resolved_chain)
    measured = dispatch_base if first and dispatch_base is not None else planning_base
    packet = build_grasp_move_request(
        side,
        goal,
        arm_base_in_base=measured,
        q_ref=ref,
        profile=resolved_profile,
        grip_opening=grip,
    )["XquatMoveReq"]
    if grip is not None:
        mapper = GripperMapper(resolved_profile.grippers[side])
        packet["gpos"] = [float(mapper.target(float(grip)))]

    target = planning_base @ pose_to_matrix(
        [*packet["target_xyz"], *packet["target_quat"]]
    )
    task["fast_planning"] = True
    way = task["waypoints"][0]["arms"]
    if idx == 1:
        way.reverse()
        task["arms"].reverse()
    for i, arm_side in enumerate(ARM_NAMES):
        side_indices = (
            resolved_chain.left_arm_indices
            if arm_side == "left"
            else resolved_chain.right_arm_indices
        )
        position = [float(q[j]) for j in side_indices]
        snap["arms"][i]["position"] = position
        task["arms"][i]["reference_posture"] = (
            packet["q_ref"] if idx == i else position
        )
    active = task["arms"][idx]
    for key in ("linear_velocity_mps", "angular_velocity_rad_s"):
        active[key] = packet[key]
    task.pop("gripper_targets_percent", None)
    if packet["gpos"]:
        task["gripper_targets_percent"] = [None, None]
        task["gripper_targets_percent"][idx] = packet["gpos"] * 2
    pos = target[:3, 3]
    way[idx]["pose_in_base"] = {
        "position": pos.tolist(),
        "orientation_xyzw": Rotation.from_matrix(target[:3, :3]).as_quat().tolist(),
    }
    radius = (
        np.array(template["task"]["grasp_contact_box_m"][3:])
        - template["task"]["grasp_contact_box_m"][:3]
    ) / 2.0
    task["grasp_contact_box_m"] = np.r_[pos - radius, pos + radius].tolist()
    return req, packet
