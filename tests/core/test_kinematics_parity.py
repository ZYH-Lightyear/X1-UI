"""Exact numerical equivalence tests (< 1e-12, stricter than mandated < 1e-9)
verifying x1_core.kinematics and x1_core.protocol.receipts against standalone
golden reference algebraic implementations, tracked telemetry fixtures
(Prototype 2 robot-106-hq & Prototype 3 robot-311-hq), and unconditional
KSystem JSON Schema validation from configs/schemas/ksystem_protocol_schema.json.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation

from x1_core.kinematics.cameras import (
    RegisteredHeadDepth,
    build_observation_cameras,
    letterbox_image,
    locate,
    pixel_to_3d,
    project_resized_head_depth_pixel,
)
from x1_core.kinematics.grippers import GripperMapper, build_gripper_request
from x1_core.kinematics.requests import (
    build_cartesian_step_request,
    build_dual_trajectory,
    build_dual_xquat_move,
    build_go_home,
    build_grasp_move_request,
    build_preset_whole_body,
    build_xquat_move,
)
from x1_core.kinematics.transforms import (
    FrameMapper,
    KinematicChain,
    arm_base_in_base,
    decode_grasp_pose,
    grasp_goal_to_arm_base_xquat,
    grasp_pose_in_table,
    head_camera_in_base,
    matrix_to_pose,
    matrix_to_pose9,
    pose9_to_matrix,
    pose_to_matrix,
    quat_mul,
    quat_to_rpy_xyz,
    relative_pose,
    rpy_xyz_to_quat,
    table_to_base_transform,
    world_from_base_transform,
)
from x1_core.profile import load_ksystem_schema, load_profile, profile_from_dict
from x1_core.protocol.receipts import (
    PLANNING_ENDS,
    PROTECTION_FLAGS,
    is_cancelled_execution,
    is_planning_not_executed,
    is_stationary,
    validate_dual_arm_resources,
    verify_correlated_result,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


# ---------------------------------------------------------------------------
# Standalone Golden Reference Algebraic Implementations (zero external files)
# ---------------------------------------------------------------------------


def _ref_quat_mul(a: list[float], b: list[float]) -> list[float]:
    x, y, z, w = a
    X, Y, Z, W = b
    return [
        w * X + x * W + y * Z - z * Y,
        w * Y - x * Z + y * W + z * X,
        w * Z + x * Y - y * X + z * W,
        w * W - x * X - y * Y - z * Z,
    ]


def _ref_relative_pose(parent: list[float], child: list[float]) -> list[float]:
    inv = [-parent[3], -parent[4], -parent[5], parent[6]]
    delta = [child[k] - parent[k] for k in range(3)] + [0.0]
    xyz = _ref_quat_mul(_ref_quat_mul(inv, delta), parent[3:])[:3]
    q = _ref_quat_mul(inv, child[3:])
    norm = math.sqrt(sum(c * c for c in q))
    return xyz + [c / norm for c in q]


def _ref_rot6d_to_matrix(rot6: np.ndarray) -> np.ndarray:
    a = rot6[:3] / np.linalg.norm(rot6[:3])
    b = rot6[3:6] - a * (a @ rot6[3:6])
    b = b / np.linalg.norm(b)
    return np.column_stack([a, b, np.cross(a, b)])


def _ref_rpy_to_quat(rpy: list[float]) -> list[float]:
    r, p, y = [0.5 * v for v in rpy]
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def _ref_quat_to_rpy(q: list[float]) -> list[float]:
    norm = math.sqrt(sum(c * c for c in q))
    x, y, z, w = [c / norm for c in q]
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return [roll, pitch, yaw]


def _ref_skydive_step_request(step: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
    arm = int(step["arm"] == "right")
    axis, amount = step["axis"], step["amount"]
    if axis == "grip":
        return {
            "SetGripperReq": {
                "arm_id": arm,
                "angle": 100.0 if amount > 0 else 0.0,
                "delta_angle": None,
                "max_current": None,
                "timeout": 3.0,
                "check": True,
            }
        }
    feedback = info["arms"][arm]
    ee = list(feedback["ee_xquat_in_base"])
    if axis in ("x", "y", "z"):
        offset = [0.0, 0.0, 0.0, 0.0]
        offset["xyz".index(axis)] = amount / 1000.0
        if step["frame"] == "local":
            x, y, z, w = ee[3:]
            offset = _ref_quat_mul(_ref_quat_mul(ee[3:], offset), [-x, -y, -z, w])
        ee[:3] = [p + d for p, d in zip(ee[:3], offset)]
    else:
        half = math.radians(amount) * 0.5
        delta = [0.0, 0.0, 0.0, math.cos(half)]
        delta[("roll", "pitch", "yaw").index(axis)] = math.sin(half)
        ee[3:] = (
            _ref_quat_mul(delta, ee[3:])
            if step["frame"] == "world"
            else _ref_quat_mul(ee[3:], delta)
        )
    goal = _ref_relative_pose(info["arm_base_xquat_in_base"], ee)
    return {
        "XquatMoveReq": {
            "arm_id": arm,
            "target_xyz": goal[:3],
            "target_quat": goal[3:],
            "position_frame": "arm_base_link",
            "orientation_frame": "arm_base_link",
            "ik_domain": "arm_only",
            "motion_planning": True,
            "interpolation": "linear",
            "execution_policy": "enqueue",
            "completion_policy": "settled",
            "gpos": [],
            "rotation_weights": [],
            "force_threshold": [],
            "q_ref": feedback["qpos"],
            "locked_joints": [],
        }
    }


def _assert_pose7_allclose_up_to_quat_sign(
    actual_pose7: list[float] | np.ndarray,
    expected_pose7: list[float] | np.ndarray,
    *,
    atol: float = 1e-13,
) -> None:
    actual = np.asarray(actual_pose7, dtype=float).copy()
    expected = np.asarray(expected_pose7, dtype=float)
    if float(np.dot(actual[3:], expected[3:])) < 0.0:
        actual[3:] *= -1.0
    np.testing.assert_allclose(actual, expected, atol=atol)


def _make_ksystem_execute_validator() -> Any:
    schema = load_ksystem_schema(env={})["methods"]["execute_manipulation"]["params"]
    cls = jsonschema.validators.validator_for(schema)
    cls.check_schema(schema)
    return cls(schema)


def test_v2_and_v3_21dof_fk_and_flange_transforms_against_tracked_telemetry() -> None:
    """Verify 21-DOF torso + dual-arm forward kinematics and flange_to_ee_xyzw on BOTH
    Prototype 2 (x1_106_v2) and Prototype 3 (x1_311_v3) against tracked real telemetry.
    """
    p106 = load_profile("x1_106_v2", env={})
    v2_chain = KinematicChain.from_profile(p106)
    status_106 = json.loads(
        (FIXTURES_DIR / "robot_106_final_status.json").read_text(encoding="utf-8")
    )
    info_106 = status_106["robot_info"]
    q_106 = info_106["motor_angles_rad"]

    _assert_pose7_allclose_up_to_quat_sign(
        matrix_to_pose(arm_base_in_base(q_106, v2_chain)),
        info_106["arm_base_xquat_in_base"],
        atol=1e-13,
    )
    for idx, side in enumerate(("left", "right")):
        arm_cfg = p106.arms[side]
        T_ee_106 = v2_chain.forward_transform(arm_cfg.ee_frame, q_106)
        _assert_pose7_allclose_up_to_quat_sign(
            matrix_to_pose(T_ee_106),
            info_106["arms"][idx]["ee_xquat_in_base"],
            atol=1e-13,
        )
        T_flange_ee_106 = v2_chain.forward_transform(
            arm_cfg.ee_frame,
            [0.0] * 21,
            parent_frame=arm_cfg.flange_frame,
        )
        np.testing.assert_allclose(
            T_flange_ee_106,
            pose_to_matrix(arm_cfg.flange_to_ee_xyzw),
            atol=1e-14,
        )

    p311 = load_profile("x1_311_v3", env={})
    v3_chain = KinematicChain.from_profile(p311)
    info_311 = json.loads(
        (FIXTURES_DIR / "robot_311_sample.json").read_text(encoding="utf-8")
    )[0]["info"]
    q_311 = info_311["motor_angles_rad"]

    _assert_pose7_allclose_up_to_quat_sign(
        matrix_to_pose(arm_base_in_base(q_311, v3_chain)),
        info_311["arm_base_xquat_in_base"],
        atol=1e-13,
    )
    for idx, side in enumerate(("left", "right")):
        arm_cfg = p311.arms[side]
        T_ee_311 = v3_chain.forward_transform(arm_cfg.ee_frame, q_311)
        _assert_pose7_allclose_up_to_quat_sign(
            matrix_to_pose(T_ee_311),
            info_311["arms"][idx]["ee_xquat_in_base"],
            atol=1e-13,
        )
        T_flange_ee_311 = v3_chain.forward_transform(
            arm_cfg.ee_frame,
            [0.0] * 21,
            parent_frame=arm_cfg.flange_frame,
        )
        np.testing.assert_allclose(
            T_flange_ee_311,
            pose_to_matrix(arm_cfg.flange_to_ee_xyzw),
            atol=1e-14,
        )


def test_parity_with_roboapi_geometry_pose_frames_and_plan_block() -> None:
    validator = _make_ksystem_execute_validator()
    p106 = load_profile("x1_106_v2", env={})

    rng = np.random.default_rng(20261225)
    for _ in range(30):
        q_a = Rotation.random(random_state=rng).as_quat().tolist()
        q_b = Rotation.random(random_state=rng).as_quat().tolist()
        p_a = [*rng.uniform(-0.5, 0.5, size=3).tolist(), *q_a]
        p_b = [*rng.uniform(-0.5, 0.5, size=3).tolist(), *q_b]

        np.testing.assert_allclose(quat_mul(q_a, q_b), _ref_quat_mul(q_a, q_b), atol=1e-15)
        np.testing.assert_allclose(
            relative_pose(p_a, p_b), _ref_relative_pose(p_a, p_b), atol=1e-15
        )

        T_new = pose_to_matrix(p_a)
        T_ref = np.eye(4, dtype=float)
        T_ref[:3, :3] = Rotation.from_quat(p_a[3:]).as_matrix()
        T_ref[:3, 3] = p_a[:3]
        np.testing.assert_allclose(T_new, T_ref, atol=1e-15)
        _assert_pose7_allclose_up_to_quat_sign(matrix_to_pose(T_new), p_a, atol=1e-14)

        p9_new = matrix_to_pose9(T_new)
        p9_ref = [*T_ref[:3, 3].tolist(), *T_ref[:3, 0].tolist(), *T_ref[:3, 1].tolist()]
        np.testing.assert_allclose(p9_new, p9_ref, atol=1e-15)
        T_from_p9_ref = np.eye(4, dtype=float)
        T_from_p9_ref[:3, :3] = _ref_rot6d_to_matrix(np.asarray(p9_ref[3:9]))
        T_from_p9_ref[:3, 3] = p9_ref[:3]
        np.testing.assert_allclose(pose9_to_matrix(p9_new), T_from_p9_ref, atol=1e-15)

        for side in ("left", "right"):
            fm = FrameMapper(p106.arms[side])
            obs_new = fm.observe(p_a)
            _assert_pose7_allclose_up_to_quat_sign(fm.target(obs_new), p_a, atol=1e-14)

            gm = GripperMapper(p106.grippers[side])
            knots_n = np.asarray(p106.grippers[side].native_values, dtype=float)
            knots_o = np.asarray(p106.grippers[side].openings, dtype=float)
            order = np.argsort(knots_o)
            for native_val in (-5.0, 0.0, 37.5, 100.0, 104.2):
                assert abs(gm.observe(native_val) - float(np.interp(native_val, knots_n, knots_o))) < 1e-15
            for open_val in (0.0, 0.25, 0.89, 0.9, 1.0):
                expected_native = float(np.interp(open_val, knots_o[order], knots_n[order]))
                assert abs(gm.target(open_val) - expected_native) < 1e-15
                expected_sw = gm.target(1.0 if open_val >= 0.9 else 0.0)
                assert abs(gm.switch_target(open_val, 0.9) - expected_sw) < 1e-15

    sample_info = json.loads(
        (FIXTURES_DIR / "robot_106_final_status.json").read_text(encoding="utf-8")
    )["robot_info"]
    ws_bounds = [[-1.0, 1.0], [-1.0, 1.0], [0.0, 2.0]]
    raw_profile_dict = json.loads(
        (REPO_ROOT / "configs/robots/x1_106_v2.json").read_text(encoding="utf-8")
    )
    raw_profile_dict["motion"]["workspace_base_m"] = ws_bounds
    p106_ws = profile_from_dict(
        raw_profile_dict,
        base_dir=REPO_ROOT / "configs/robots",
        env={},
    )

    body: dict[str, Any] = {}
    for arm_idx, side in enumerate(("left", "right")):
        fm = FrameMapper(p106_ws.arms[side])
        ee0 = list(sample_info["arms"][arm_idx]["ee_xquat_in_base"])
        rows = []
        grips = []
        for step_k in range(1, 6):
            ee_step = [
                ee0[0] + 0.003 * step_k,
                ee0[1] - 0.002 * step_k,
                ee0[2] + 0.001 * step_k,
                *ee0[3:],
            ]
            rows.append(fm.observe(ee_step))
            grips.append([round(0.18 * step_k, 2)])
        body[f"{side}_arm"] = rows
        body[f"{side}_gripper"] = grips

    new_block_pkt = build_dual_trajectory(
        body,
        p106_ws,
        sample_info,
        position_frame="base_link",
        ik_domain="auto",
        enforce_safety_bounds=True,
        include_velocities=True,
        use_command_policy=False,
    )
    validator.validate(new_block_pkt)
    new_block = new_block_pkt["DualFollowXquatTrajectoryReq"]
    assert new_block["position_frame"] == "base_link"
    assert new_block["ik_domain"] == "auto"
    np.testing.assert_allclose(new_block["segment_durations_s"], [1.0 / 30.0] * 5, atol=1e-15)

    new_preview_pkt = build_dual_trajectory(
        body,
        p106_ws,
        sample_info,
        position_frame="arm_base_link",
        ik_domain="arm_only",
        enforce_safety_bounds=False,
        include_velocities=False,
        use_command_policy=True,
    )
    validator.validate(new_preview_pkt)
    new_preview = new_preview_pkt["DualFollowXquatTrajectoryReq"]
    assert new_preview["position_frame"] == "arm_base_link"
    assert new_preview["ik_domain"] == "arm_only"
    assert new_preview["gpos_0"] == [0.0, 0.0, 0.0, 0.0, 100.0]

    bad_body_jump = copy.deepcopy(body)
    ee_far = [
        sample_info["arms"][0]["ee_xquat_in_base"][0] + 0.05,
        *sample_info["arms"][0]["ee_xquat_in_base"][1:],
    ]
    bad_body_jump["left_arm"][0] = FrameMapper(p106_ws.arms["left"]).observe(ee_far)
    with pytest.raises(ValueError, match="Discontinuous position target"):
        build_dual_trajectory(
            bad_body_jump,
            p106_ws,
            sample_info,
            position_frame="base_link",
            ik_domain="auto",
            enforce_safety_bounds=True,
        )


def test_parity_with_task_receipts_and_pear_euler() -> None:
    cases = [
        (
            {
                "status": 1,
                "stage": "terminal_validation",
                "code": "target_unreachable",
                "terminal_reason": "failed",
                "execution_ids": [],
                "execution_lineage_truncated": False,
                "resources": [],
            },
            True,
            False,
        ),
        (
            {
                "status": 1,
                "stage": "execution",
                "code": "target_unreachable",
                "terminal_reason": "failed",
                "execution_ids": ["1"],
                "execution_lineage_truncated": False,
                "resources": [],
            },
            False,
            False,
        ),
        (
            {
                "status": 2,
                "stage": "execution",
                "code": "cancelled",
                "terminal_reason": "cancelled",
                "execution_ids": ["2"],
                "resources": [{"status": 2, "code": "cancelled"}],
            },
            False,
            True,
        ),
    ]
    for c, exp_not_exec, exp_cancel in cases:
        key = (c["status"], c["stage"], c["code"], c["terminal_reason"])
        assert is_planning_not_executed(c) is exp_not_exec
        assert (key in PLANNING_ENDS and not c["execution_ids"]) is exp_not_exec
        assert is_cancelled_execution(c) is exp_cancel

    env = {
        "action_id": "a1",
        "server_boot_id": "b1",
        "result": {"action_id": "a1", "status": 0},
    }
    assert verify_correlated_result("a1", "b1", env) == {"action_id": "a1", "status": 0}

    force_ok = {
        "status": 0,
        "stage": "completed",
        "code": "none",
        "completion_policy": "force_stop_settled",
        "resources": [
            {
                "resource": "left_arm",
                "status": 0,
                "stage": "completed",
                "code": "none",
                "stopped_by_force": True,
                "terminal_reason": "force_threshold_reached",
            },
            {
                "resource": "right_arm",
                "status": 0,
                "stage": "completed",
                "code": "none",
                "target_reached": True,
            },
        ],
    }
    assert validate_dual_arm_resources(force_ok) == ["left_arm"]
    assert "stopped_by_force" in PROTECTION_FLAGS

    st_sample = {
        "controller_available": True,
        "actions": [],
        "total_actions": 0,
        "actions_truncated": False,
        "cancel_requested": False,
    }
    arm_s = {
        "running": False,
        "finished": True,
        "servo_active": False,
        "servo_braking": False,
    }
    info_sample = {
        "sensor_stale": False,
        "controller_running": False,
        "controller_finished": True,
        "motor_angles_valid": [True] * 21,
        "arms": [arm_s, arm_s],
    }
    assert is_stationary(st_sample, info_sample) is True

    rng = np.random.default_rng(7)
    for _ in range(25):
        angles = rng.uniform(-1.2, 1.2, size=3).tolist()
        q_new = rpy_xyz_to_quat(angles)
        q_old = _ref_rpy_to_quat(angles)
        np.testing.assert_allclose(q_new, q_old, atol=1e-15)
        np.testing.assert_allclose(quat_to_rpy_xyz(q_new), _ref_quat_to_rpy(q_old), atol=1e-15)

    depth_m = np.full((12, 16), 0.72, dtype=np.float32)
    intr = {"fx": 216.24, "fy": 211.43, "cx": 8.0, "cy": 6.0}
    pt_new = pixel_to_3d(depth_m, 10, 7, intr)
    expected_pt = [
        (10 - intr["cx"]) * float(depth_m[7, 10]) / intr["fx"],
        (7 - intr["cy"]) * float(depth_m[7, 10]) / intr["fy"],
        float(depth_m[7, 10]),
    ]
    np.testing.assert_allclose(pt_new, expected_pt, atol=1e-15)


def test_parity_with_riemann_cameras_frames_codec_and_depth() -> None:
    validator = _make_ksystem_execute_validator()

    p311 = load_profile("x1_311_v3", env={})
    chain = KinematicChain.from_profile(p311)
    cam_cal = p311.load_camera_calibration()
    w_from_b = p311.table.world_from_base()

    ref_base_T_table = np.array(
        [[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    ref_world_from_base = np.linalg.inv(ref_base_T_table)
    np.testing.assert_allclose(p311.table.base_T_table(), ref_base_T_table, atol=1e-15)
    np.testing.assert_allclose(w_from_b, ref_world_from_base, atol=1e-15)
    np.testing.assert_allclose(table_to_base_transform(), ref_base_T_table, atol=1e-15)
    np.testing.assert_allclose(world_from_base_transform(), ref_world_from_base, atol=1e-15)

    sample = json.loads(
        (FIXTURES_DIR / "robot_311_sample.json").read_text(encoding="utf-8")
    )[0]["info"]
    joints = sample["motor_angles_rad"]

    T_arm_new = arm_base_in_base(joints, chain)
    T_head_new = head_camera_in_base(joints, chain, cam_cal["extrinsics"]["head"])

    # Golden reference head camera FK with yaw/pitch axis points
    h_ext = cam_cal["extrinsics"]["head"]
    T_h_ref = np.eye(4, dtype=float)
    T_h_ref[:3, :3] = h_ext["rotation"]
    T_h_ref[:3, 3] = h_ext["shift"]
    for key, angle in zip(("yaw", "pitch"), joints[16:18]):
        axis = np.asarray(h_ext["axes_base"][key], dtype=float)
        pt = np.asarray(h_ext["axis_points_base"][key], dtype=float)
        R_mat = Rotation.from_rotvec(axis * (angle - h_ext["reference_angles"][key])).as_matrix()
        step_T = np.eye(4, dtype=float)
        step_T[:3, :3] = R_mat
        step_T[:3, 3] = pt - R_mat @ pt
        T_h_ref = step_T @ T_h_ref
    np.testing.assert_allclose(T_head_new, T_arm_new @ T_h_ref, atol=1e-15)

    imgs = {
        "head": Image.new("RGB", (448, 252)),
        "left_wrist": Image.new("RGB", (448, 252)),
        "right_wrist": Image.new("RGB", (448, 252)),
    }
    depth_pkt = {
        "mm": np.full((352, 640), 920, dtype=np.uint16),
        "intrinsics": np.array(
            [216.2409210205078, 211.43556213378906, 324.5665283203125, 175.88150024414062]
        ),
    }

    for hd in (None, depth_pkt):
        cams_new = build_observation_cameras(
            {k: v.size for k, v in imgs.items()},
            joints=joints,
            arm_ee_poses_in_base={
                "left": sample["arms"][0]["ee_xquat_in_base"],
                "right": sample["arms"][1]["ee_xquat_in_base"],
            },
            chain=chain,
            camera_calibration=cam_cal,
            world_from_base=w_from_b,
            head_depth=hd,
        )
        # Check pixel-center scaling formula (cx + 0.5)*s - 0.5
        for name, img in imgs.items():
            if name == "head" and hd is not None:
                fx, fy, cx, cy = hd["intrinsics"]
                src_wh = (640, 352)
            else:
                intr_k = cam_cal["intrinsics"][name]
                fx, fy, cx, cy = intr_k["fx"], intr_k["fy"], intr_k["cx"], intr_k["cy"]
                src_wh = tuple(cam_cal["source_wh"])
            sx, sy = img.size[0] / src_wh[0], img.size[1] / src_wh[1]
            expected_K = np.array(
                [[sx * fx, 0.0, sx * (cx + 0.5) - 0.5], [0.0, sy * fy, sy * (cy + 0.5) - 0.5], [0.0, 0.0, 1.0]]
            )
            np.testing.assert_allclose(cams_new[name].K, expected_K, atol=1e-13)

        spot_plane = locate(cams_new["head"], (224, 160), z=0.76)
        assert spot_plane.xyz[2] == pytest.approx(0.76, abs=1e-14)

        target_3d = (0.02, 0.42, 0.80)
        uv_h = cams_new["head"].project(target_3d)
        uv_l = cams_new["left_wrist"].project(target_3d)
        assert uv_h is not None and uv_l is not None
        spot_tri = locate(cams_new["head"], uv_h, pair=(cams_new["left_wrist"], uv_l))
        np.testing.assert_allclose(spot_tri.xyz, target_3d, atol=1e-12)

    head_cam_raw = build_observation_cameras(
        {"head": (448, 252)},
        joints=joints,
        arm_ee_poses_in_base={},
        chain=chain,
        camera_calibration=cam_cal,
        world_from_base=w_from_b,
        head_depth=depth_pkt,
    )["head"]
    _, affine, rect = letterbox_image(imgs["head"], (640, 480))
    assert rect == (0, 60, 640, 360)
    letterboxed_cam = copy.deepcopy(head_cam_raw)
    letterboxed_cam.K = affine @ head_cam_raw.K
    letterboxed_cam.size = (640, 480)
    reg_depth = RegisteredHeadDepth(letterboxed_cam, depth_pkt["mm"], rect)
    assert reg_depth.spot((320.0, 240.0)) is not None
    assert reg_depth.spot((320.0, 5.0)) is None

    sp_depth_n = project_resized_head_depth_pixel(
        depth_pkt["mm"],
        depth_pkt["intrinsics"],
        joints,
        (210, 140),
        (448, 252),
        chain=chain,
        head_extrinsics=cam_cal["extrinsics"]["head"],
        world_from_base=w_from_b,
    )
    fx, fy, cx, cy = depth_pkt["intrinsics"]
    u_ref = (210 + 0.5) * (640 / 448) - 0.5
    v_ref = (140 + 0.5) * (352 / 252) - 0.5
    z_ref = 0.920
    p_ref = w_from_b @ T_head_new @ np.array([(u_ref - cx) * z_ref / fx, (v_ref - cy) * z_ref / fy, z_ref, 1.0])
    np.testing.assert_allclose(sp_depth_n.xyz, p_ref[:3], atol=1e-14)

    for arm_idx, side in enumerate(("left", "right")):
        ee_pose = sample["arms"][arm_idx]["ee_xquat_in_base"]
        qpos = sample["arms"][arm_idx]["qpos"]
        ee_grasp_mat = p311.arms[side].ee_to_grasp.as_matrix()  # type: ignore[union-attr]
        read_new = decode_grasp_pose(ee_pose, world_from_base=w_from_b, ee_to_grasp=ee_grasp_mat)

        T_ref_tcp = w_from_b @ pose_to_matrix(ee_pose) @ ee_grasp_mat
        h_deg, p_deg, r_deg = Rotation.from_matrix(T_ref_tcp[:3, :3]).as_euler("ZYX", degrees=True)
        np.testing.assert_allclose(read_new.xyz, T_ref_tcp[:3, 3], atol=1e-14)
        np.testing.assert_allclose(
            read_new.angles_deg,
            (float(p_deg), float((h_deg + 90.0) % 360.0 - 180.0), float(r_deg)),
            atol=1e-12,
        )

        goal_T_new = grasp_pose_in_table([0.08, 0.44, 0.85], 45.0, -15.0, 10.0)
        xyz_n, q_n = grasp_goal_to_arm_base_xquat(
            goal_T_new,
            base_T_table=p311.table.base_T_table(),
            base_T_arm_base=T_arm_new,
            ee_T_grasp=ee_grasp_mat,
        )
        T_goal_arm = np.linalg.inv(T_arm_new) @ ref_base_T_table @ goal_T_new @ np.linalg.inv(ee_grasp_mat)
        np.testing.assert_allclose(xyz_n, T_goal_arm[:3, 3], atol=1e-14)
        np.testing.assert_allclose(q_n, Rotation.from_matrix(T_goal_arm[:3, :3]).as_quat(), atol=1e-14)

        req_new = build_grasp_move_request(
            side,
            goal_T_new,
            arm_base_in_base=T_arm_new,
            q_ref=qpos,
            profile=p311,
        )
        validator.validate(req_new)
        assert req_new["XquatMoveReq"]["linear_velocity_mps"] == pytest.approx(0.25)
        assert req_new["XquatMoveReq"]["angular_velocity_rad_s"] == pytest.approx(0.785)


def test_parity_with_skydive_steps_and_unconditional_ksystem_json_schema() -> None:
    sample = json.loads(
        (FIXTURES_DIR / "robot_311_sample.json").read_text(encoding="utf-8")
    )[0]["info"]
    validator = _make_ksystem_execute_validator()

    for side in ("left", "right"):
        for j, axis in enumerate(("x", "y", "z", "roll", "pitch", "yaw", "grip")):
            for frame in ("world", "local"):
                for sign in (1, -1):
                    amount = sign * (40 if j < 3 else 5 if j < 6 else 1)
                    step = {"arm": side, "axis": axis, "amount": amount, "frame": frame}
                    new_req = build_cartesian_step_request(step, sample)
                    old_req = _ref_skydive_step_request(step, sample)
                    validator.validate(new_req)
                    if "SetGripperReq" in old_req:
                        assert new_req == old_req
                    else:
                        n_xq = new_req["XquatMoveReq"]
                        o_xq = old_req["XquatMoveReq"]
                        assert set(n_xq.keys()) == set(o_xq.keys())
                        np.testing.assert_allclose(
                            n_xq["target_xyz"], o_xq["target_xyz"], atol=1e-15
                        )
                        np.testing.assert_allclose(
                            n_xq["target_quat"], o_xq["target_quat"], atol=1e-15
                        )
                        for k in (
                            "arm_id",
                            "position_frame",
                            "orientation_frame",
                            "ik_domain",
                            "q_ref",
                            "locked_joints",
                        ):
                            assert n_xq[k] == o_xq[k]

    extra_requests = [
        build_xquat_move(
            "left",
            [0.3, 0.2, 0.1],
            [0.0, 0.0, 0.0, 1.0],
            linear_velocity_mps=0.25,
            angular_velocity_rad_s=0.785,
        ),
        build_dual_xquat_move(
            [0.3, 0.2, 0.9],
            [0.0, 0.0, 0.0, 1.0],
            [0.3, -0.2, 0.9],
            [0.0, 0.0, 0.0, 1.0],
            linear_velocity_mps=0.02,
            angular_velocity_rad_s=0.15,
        ),
        build_gripper_request("right", "open"),
        build_go_home("left"),
        build_preset_whole_body("home", speed_scale=0.1),
    ]
    for req in extra_requests:
        validator.validate(req)
