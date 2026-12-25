"""Translate the same X1 arm_base_link packet into KSystem's offline planning protocol."""

from copy import deepcopy
import json
import numpy as np
from scipy.spatial.transform import Rotation

from scene import OFFLINE, ROOT, HERE
from cameras import base_arm, from_pose, WORLD_FROM_BASE
from frames import grasp_goal
from x1_codec import ARMS, EE_GRASP, move_request

RUN = ROOT / "work/riemann-rua/task-20261224-225227-512234"


def capture(number):
    return json.loads((OFFLINE / "req" / f"{number}.json").read_text())


def recorded_dispatch(number):
    """Reconstruct the dispatch-time arm base independently of the later planning pose."""
    if (RUN / "events.jsonl").is_file():
        c, pkt = _from_archive(number)
    else:
        row = json.loads((HERE / "build/alignment.json").read_text())["dispatch"][
            str(number)
        ]
        c, pkt = row["command"], row["packet"]
    local = from_pose(pkt["target_xyz"] + pkt["target_quat"])
    goal = grasp_goal(c["xyz"], *c["angles"])
    return (
        WORLD_FROM_BASE.T @ goal @ np.linalg.inv(EE_GRASP) @ np.linalg.inv(local),
        c,
        pkt,
    )


def _from_archive(number):
    commands = {}
    with (RUN / "events.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            if "command" in e:
                c = e["command"]
                commands[c["id"]] = c
            a = e.get("action")
            if a and int(a["receipt"]["action_id"]) == number:
                c = commands[a["id"]]
                pkt = a["request"]["XquatMoveReq"]
                return c, pkt
    raise ValueError(f"No dispatch for {number}")


def request_for(template, obs, arm, goal, grip, first, dispatch_base, sequence, time_s):
    req = deepcopy(template)
    snap, t = req["snapshot"], req["task"]
    idx = ARMS.index(arm)
    q = obs["joints"]
    # The journal stores the arm boundary and independent q_ref separately.
    ref = t["arms"][idx]["reference_posture"] if first else q[8 * idx : 8 * idx + 7]
    snap["body"]["position"] = list(q[16:21])
    if not first:
        snap["sequence"] += sequence
        snap["monotonic_time_s"] += time_s
        for part in [snap["body"], *snap["arms"]]:
            for field in ("velocity", "acceleration"):
                part[field] = [0.0] * len(part["position"])
        snap["gripper_opening_percent"] = [q[7], q[15]]
    planning_base = base_arm(q)
    measured = dispatch_base if first and dispatch_base is not None else planning_base
    packet = move_request(arm, goal, measured, ref)["XquatMoveReq"]
    if grip is not None:
        packet["gpos"] = [float(grip * 100)]
    target = planning_base @ from_pose(packet["target_xyz"] + packet["target_quat"])
    t["fast_planning"] = True  # effective value in the recorded KSystem planner report
    way = t["waypoints"][0]["arms"]
    if idx == 1:
        way.reverse()
        t["arms"].reverse()
    for i in range(2):
        position = list(q[8 * i : 8 * i + 7])
        snap["arms"][i]["position"] = position
        t["arms"][i]["reference_posture"] = packet["q_ref"] if idx == i else position
    active = t["arms"][idx]
    for key in ("linear_velocity_mps", "angular_velocity_rad_s"):
        active[key] = packet[key]
    t.pop("gripper_targets_percent", None)
    if packet["gpos"]:
        t["gripper_targets_percent"] = [None, None]
        # Single-waypoint grip is a constant target along the segment.
        t["gripper_targets_percent"][idx] = packet["gpos"] * 2
    pos = target[:3, 3]
    way[idx]["pose_in_base"] = dict(
        position=pos.tolist(),
        orientation_xyzw=Rotation.from_matrix(target[:3, :3]).as_quat().tolist(),
    )
    radius = (
        np.array(template["task"]["grasp_contact_box_m"][3:])
        - template["task"]["grasp_contact_box_m"][:3]
    ) / 2
    t["grasp_contact_box_m"] = np.r_[pos - radius, pos + radius].tolist()
    return req, packet
