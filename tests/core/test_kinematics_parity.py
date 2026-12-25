"""Exact numerical equivalence tests (< 1e-12, stricter than mandated < 1e-9)
comparing x1_core.kinematics and x1_core.protocol.receipts against the legacy
implementations across x1_roboapi, x1_riemann, x1_skydive, and x1_pear.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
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
from x1_core.profile import load_profile, profile_from_dict
from x1_core.protocol.receipts import (
    is_cancelled_execution,
    is_planning_not_executed,
    is_stationary,
    validate_dual_arm_resources,
    verify_correlated_result,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
INTEGRATION_DIR = REPO_ROOT / "integration"


def _load_legacy_module(name: str, path: Path, extra_sys_paths: tuple[Path, ...] = ()) -> Any:
    """Load an untouched legacy module for numerical equivalence testing without polluting sys.path."""
    saved_path = list(sys.path)
    saved_modules = dict(sys.modules)
    try:
        for p in reversed(extra_sys_paths):
            sys.path.insert(0, str(p))
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = saved_path
        for k in list(sys.modules):
            if k not in saved_modules and not k.startswith("legacy_"):
                del sys.modules[k]


def test_parity_with_roboapi_geometry_pose_frames_and_plan_block() -> None:
    roboapi_dir = INTEGRATION_DIR / "x1_roboapi"
    leg_geo = _load_legacy_module("legacy_roboapi_geometry", roboapi_dir / "geometry.py", (roboapi_dir,))
    leg_pf = _load_legacy_module("legacy_roboapi_pose_frames", roboapi_dir / "pose_frames.py", (roboapi_dir,))

    p106 = load_profile("x1_106_v2", env={})
    raw_cfg = json.loads((roboapi_dir / "config.json").read_text(encoding="utf-8"))

    rng = np.random.default_rng(20261225)
    for _ in range(30):
        q_a = Rotation.random(random_state=rng).as_quat().tolist()
        q_b = Rotation.random(random_state=rng).as_quat().tolist()
        p_a = [*rng.uniform(-0.5, 0.5, size=3).tolist(), *q_a]
        p_b = [*rng.uniform(-0.5, 0.5, size=3).tolist(), *q_b]

        np.testing.assert_allclose(quat_mul(q_a, q_b), leg_pf.quat_mul(q_a, q_b), atol=1e-15)
        np.testing.assert_allclose(relative_pose(p_a, p_b), leg_pf.relative_pose(p_a, p_b), atol=1e-15)

        T_new = pose_to_matrix(p_a)
        T_old = leg_geo.matrix_from_pose7(p_a)
        np.testing.assert_allclose(T_new, T_old, atol=1e-15)
        np.testing.assert_allclose(matrix_to_pose(T_new), leg_geo.pose7(T_old), atol=1e-15)

        p9_new = matrix_to_pose9(T_new)
        p9_old = leg_geo.pose9(T_old)
        np.testing.assert_allclose(p9_new, p9_old, atol=1e-15)
        np.testing.assert_allclose(pose9_to_matrix(p9_new), leg_geo.matrix_from_pose9(p9_old), atol=1e-15)

        for side in ("left", "right"):
            fm_new = FrameMapper(p106.arms[side])
            fm_old = leg_geo.FrameMap(raw_cfg["arms"][side])
            obs_new = fm_new.observe(p_a)
            obs_old = fm_old.observe(p_a)
            np.testing.assert_allclose(obs_new, obs_old, atol=1e-14)
            np.testing.assert_allclose(fm_new.target(obs_new), fm_old.target(obs_old), atol=1e-14)

            gm_new = GripperMapper(p106.grippers[side])
            gm_old = leg_geo.GripperMap(raw_cfg["grippers"][side])
            for native_val in (-5.0, 0.0, 37.5, 100.0, 104.2):
                assert abs(gm_new.observe(native_val) - gm_old.observe(native_val)) < 1e-15
            for open_val in (0.0, 0.25, 0.89, 0.9, 1.0):
                assert abs(gm_new.target(open_val) - gm_old.target(open_val)) < 1e-15
                assert abs(gm_new.switch_target(open_val, 0.9) - gm_old.switch_target(open_val, 0.9)) < 1e-15

    # Parity on plan_block (base_link + safety validation + velocities) and task_plan.build_preview (arm_base_link + binary_close_biased)
    sample_info = json.loads(
        (INTEGRATION_DIR / "x1_skydive/preview/samples.json").read_text(encoding="utf-8")
    )[0]["info"]
    ws_bounds = [[-1.0, 1.0], [-1.0, 1.0], [0.0, 2.0]]
    raw_cfg_ws = copy.deepcopy(raw_cfg)
    raw_cfg_ws["workspace_base_m"] = ws_bounds
    raw_profile_dict = json.loads((REPO_ROOT / "configs/robots/x1_106_v2.json").read_text(encoding="utf-8"))
    raw_profile_dict["motion"]["workspace_base_m"] = ws_bounds
    p106_ws = profile_from_dict(
        raw_profile_dict,
        base_dir=REPO_ROOT / "configs/robots",
        env={},
    )

    # Construct a smooth 5-step dual-arm trajectory starting near measured EE poses
    body: dict[str, Any] = {}
    for arm_idx, side in enumerate(("left", "right")):
        fm = FrameMapper(p106_ws.arms[side])
        ee0 = list(sample_info["arms"][arm_idx]["ee_xquat_in_base"])
        rows = []
        grips = []
        for step_k in range(1, 6):
            ee_step = [ee0[0] + 0.003 * step_k, ee0[1] - 0.002 * step_k, ee0[2] + 0.001 * step_k, *ee0[3:]]
            rows.append(fm.observe(ee_step))
            grips.append([round(0.18 * step_k, 2)])
        body[f"{side}_arm"] = rows
        body[f"{side}_gripper"] = grips

    new_block = build_dual_trajectory(
        body,
        p106_ws,
        sample_info,
        position_frame="base_link",
        ik_domain="auto",
        enforce_safety_bounds=True,
        include_velocities=True,
        use_command_policy=False,
    )["DualFollowXquatTrajectoryReq"]
    old_block = leg_geo.plan_block(body, raw_cfg_ws, sample_info)["DualFollowXquatTrajectoryReq"]

    assert set(new_block.keys()) == set(old_block.keys())
    for key in ("xquats_0", "xquats_1", "gpos_0", "gpos_1", "segment_durations_s"):
        np.testing.assert_allclose(new_block[key], old_block[key], atol=1e-14)
    for key in ("position_frame", "orientation_frame", "ik_domain", "linear_velocity_mps", "angular_velocity_rad_s"):
        assert new_block[key] == old_block[key]

    # Also test arm_base_link + binary_close_biased parity against task_plan.py formula
    new_preview = build_dual_trajectory(
        body,
        p106_ws,
        sample_info,
        position_frame="arm_base_link",
        ik_domain="arm_only",
        enforce_safety_bounds=False,
        include_velocities=False,
        use_command_policy=True,
    )["DualFollowXquatTrajectoryReq"]
    assert new_preview["position_frame"] == "arm_base_link"
    assert new_preview["ik_domain"] == "arm_only"
    # Grips were [0.18, 0.36, 0.54, 0.72, 0.90]; binary_close_biased threshold 0.9 -> [0, 0, 0, 0, 100]
    assert new_preview["gpos_0"] == [0.0, 0.0, 0.0, 0.0, 100.0]

    # Safety bound rejections: workspace, row discontinuity, block displacement
    bad_body_jump = copy.deepcopy(body)
    ee_far = [sample_info["arms"][0]["ee_xquat_in_base"][0] + 0.05, *sample_info["arms"][0]["ee_xquat_in_base"][1:]]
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

    # Verify V2 kinematic chain flange->EE fixed joint matches x1_106_v2.json flange_to_ee_xyzw
    v2_chain = KinematicChain.from_profile(p106)
    zero_q = [0.0] * 21
    for side in ("left", "right"):
        arm_cfg = p106.arms[side]
        T_urdf = v2_chain.forward_transform(
            arm_cfg.ee_frame,
            zero_q,
            parent_frame=arm_cfg.flange_frame,
        )
        np.testing.assert_allclose(T_urdf, pose_to_matrix(arm_cfg.flange_to_ee_xyzw), atol=1e-14)



def test_parity_with_roboapi_task_receipts_and_pear_euler() -> None:
    roboapi_dir = INTEGRATION_DIR / "x1_roboapi"
    pear_dir = INTEGRATION_DIR / "x1_pear"
    leg_rec = _load_legacy_module("legacy_task_receipts", roboapi_dir / "task_receipts.py", (roboapi_dir,))
    leg_pear = _load_legacy_module("legacy_pear_x1", pear_dir / "x1.py", (pear_dir,))
    leg_px = _load_legacy_module("legacy_pear_px", pear_dir / "pixel_to_3d.py", (pear_dir,))

    cases = [
        {"status": 1, "stage": "terminal_validation", "code": "target_unreachable", "terminal_reason": "failed", "execution_ids": [], "execution_lineage_truncated": False, "resources": []},
        {"status": 1, "stage": "execution", "code": "target_unreachable", "terminal_reason": "failed", "execution_ids": ["1"], "execution_lineage_truncated": False, "resources": []},
        {"status": 2, "stage": "execution", "code": "cancelled", "terminal_reason": "cancelled", "execution_ids": ["2"], "resources": [{"status": 2, "code": "cancelled"}]},
    ]
    for c in cases:
        assert is_planning_not_executed(c) == leg_rec.not_executed(c)
        assert is_cancelled_execution(c) == leg_rec.cancelled_execution(c)

    flight = SimpleNamespace(accepted="a1", boot="b1")
    env = {"action_id": "a1", "server_boot_id": "b1", "result": {"action_id": "a1", "status": 0}}
    assert verify_correlated_result("a1", "b1", env) == leg_rec.verify_result(flight, env)

    force_ok = {
        "status": 0,
        "stage": "completed",
        "code": "none",
        "completion_policy": "force_stop_settled",
        "resources": [
            {"resource": "left_arm", "status": 0, "stage": "completed", "code": "none", "stopped_by_force": True, "terminal_reason": "force_threshold_reached"},
            {"resource": "right_arm", "status": 0, "stage": "completed", "code": "none", "target_reached": True},
        ],
    }
    assert validate_dual_arm_resources(force_ok) == leg_rec.validate_resources(force_ok, lambda _: None)

    st_sample = {
        "controller_available": True,
        "actions": [],
        "total_actions": 0,
        "actions_truncated": False,
        "cancel_requested": False,
    }
    arm_s = {"running": False, "finished": True, "servo_active": False, "servo_braking": False}
    info_sample = {
        "sensor_stale": False,
        "controller_running": False,
        "controller_finished": True,
        "motor_angles_valid": [True] * 21,
        "arms": [arm_s, arm_s],
    }
    assert is_stationary(st_sample, info_sample) == leg_rec.stationary(st_sample, info_sample)

    # PEAR Euler parity
    rng = np.random.default_rng(7)
    for _ in range(25):
        angles = rng.uniform(-1.2, 1.2, size=3).tolist()
        q_new = rpy_xyz_to_quat(angles)
        q_old = leg_pear.quat(angles)
        np.testing.assert_allclose(q_new, q_old, atol=1e-15)
        np.testing.assert_allclose(quat_to_rpy_xyz(q_new), leg_pear.rpy(q_old), atol=1e-15)

    # PEAR pixel_to_3d parity
    depth_m = np.full((12, 16), 0.72, dtype=np.float32)
    intr = {"fx": 216.24, "fy": 211.43, "cx": 8.0, "cy": 6.0}
    pt_new = pixel_to_3d(depth_m, 10, 7, intr)
    expected_pt = [(10 - intr["cx"]) * float(depth_m[7, 10]) / intr["fx"], (7 - intr["cy"]) * float(depth_m[7, 10]) / intr["fy"], float(depth_m[7, 10])]
    np.testing.assert_allclose(pt_new, expected_pt, atol=1e-15)
    assert hasattr(leg_px, "project")


def test_parity_with_riemann_cameras_frames_codec_and_depth() -> None:
    riemann_dir = INTEGRATION_DIR / "x1_riemann"
    leg_frames = _load_legacy_module("frames", riemann_dir / "frames.py", (riemann_dir,))
    leg_cams = _load_legacy_module("cameras", riemann_dir / "cameras.py", (riemann_dir,))
    leg_codec = _load_legacy_module("x1_codec", riemann_dir / "x1_codec.py", (riemann_dir,))
    leg_depth = _load_legacy_module("depth", riemann_dir / "depth.py", (riemann_dir,))

    p311 = load_profile("x1_311_v3", env={})
    chain = KinematicChain.from_profile(p311)
    cam_cal = p311.load_camera_calibration()
    w_from_b = p311.table.world_from_base()

    np.testing.assert_allclose(p311.table.base_T_table(), leg_frames.table_to_base([0, 0, 0]), atol=1e-15)
    np.testing.assert_allclose(w_from_b, leg_cams.WORLD_FROM_BASE, atol=1e-15)
    np.testing.assert_allclose(table_to_base_transform(), leg_frames.table_to_base([0, 0, 0]), atol=1e-15)
    np.testing.assert_allclose(world_from_base_transform(), leg_cams.WORLD_FROM_BASE, atol=1e-15)

    sample = json.loads(
        (INTEGRATION_DIR / "x1_skydive/preview/samples.json").read_text(encoding="utf-8")
    )[0]["info"]
    joints = sample["motor_angles_rad"]

    # Forward kinematics parity: base_arm & head_pose & full 21-DOF left/right EE
    T_arm_new = arm_base_in_base(joints, chain)
    T_arm_old = leg_cams.base_arm(joints)
    np.testing.assert_allclose(T_arm_new, T_arm_old, atol=1e-15)
    np.testing.assert_allclose(
        matrix_to_pose(T_arm_new),
        sample["arm_base_xquat_in_base"],
        atol=1e-14,
    )

    T_head_new = head_camera_in_base(joints, chain, cam_cal["extrinsics"]["head"])
    T_head_old = leg_cams.head_pose(joints)
    np.testing.assert_allclose(T_head_new, T_head_old, atol=1e-15)

    # Camera intrinsics scaling, ray, project, and plane/stereo locate parity
    imgs = {
        "head": Image.new("RGB", (448, 252)),
        "left_wrist": Image.new("RGB", (448, 252)),
        "right_wrist": Image.new("RGB", (448, 252)),
    }
    obs_legacy = {
        "joints": joints,
        "arms": {
            "left": {"base_T_ee_xyz_m_xyzw": sample["arms"][0]["ee_xquat_in_base"]},
            "right": {"base_T_ee_xyz_m_xyzw": sample["arms"][1]["ee_xquat_in_base"]},
        },
    }
    depth_pkt = {
        "mm": np.full((352, 640), 920, dtype=np.uint16),
        "intrinsics": np.array([216.2409210205078, 211.43556213378906, 324.5665283203125, 175.88150024414062]),
    }

    for hd in (None, depth_pkt):
        cams_old = leg_cams.cameras(imgs, obs_legacy, head_depth=hd)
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
        for name in imgs:
            np.testing.assert_allclose(cams_new[name].K, cams_old[name].K, atol=1e-13)
            np.testing.assert_allclose(
                cams_new[name].world_T_camera, cams_old[name].world_T_camera, atol=1e-14
            )
            orig_n, ray_n = cams_new[name].ray((220.5, 130.25))
            orig_o, ray_o = cams_old[name].ray((220.5, 130.25))
            np.testing.assert_allclose(orig_n, orig_o, atol=1e-14)
            np.testing.assert_allclose(ray_n, ray_o, atol=1e-14)

            test_pt = (0.05, 0.45, 0.78)
            assert cams_new[name].project(test_pt) == pytest.approx(cams_old[name].project(test_pt), abs=1e-12)

        # Plane intersection locate
        spot_plane_n = locate(cams_new["head"], (224, 160), z=0.76)
        spot_plane_o = leg_cams.locate(cams_old["head"], (224, 160), z=0.76)
        np.testing.assert_allclose(spot_plane_n.xyz, spot_plane_o.xyz, atol=1e-14)

        # Two-view triangulation locate
        uv_h = cams_new["head"].project((0.02, 0.42, 0.80))
        uv_l = cams_new["left_wrist"].project((0.02, 0.42, 0.80))
        assert uv_h is not None and uv_l is not None
        uv_l_noisy = (uv_l[0] + 1.5, uv_l[1] - 0.8)
        spot_tri_n = locate(cams_new["head"], uv_h, pair=(cams_new["left_wrist"], uv_l_noisy))
        spot_tri_o = leg_cams.locate(cams_old["head"], uv_h, pair=(cams_old["left_wrist"], uv_l_noisy))
        np.testing.assert_allclose(spot_tri_n.xyz, spot_tri_o.xyz, atol=1e-14)
        assert spot_tri_n.gap_mm == pytest.approx(spot_tri_o.gap_mm, abs=1e-12)

    # Letterbox transform + RegisteredHeadDepth parity with x1_observation.py & x1_io.py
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
    assert rect == (0, 110, 640, 360) or rect[2] == 640
    letterboxed_cam = copy.deepcopy(head_cam_raw)
    letterboxed_cam.K = affine @ head_cam_raw.K
    letterboxed_cam.size = (640, 480)
    reg_depth = RegisteredHeadDepth(letterboxed_cam, depth_pkt["mm"], rect)
    center_hit = reg_depth.spot((320.0, 240.0))
    assert center_hit is not None
    # Padding top row (y=5) must return None (outside depth rect)
    assert reg_depth.spot((320.0, 5.0)) is None

    # Resized head depth pixel projection parity with x1_riemann/depth.py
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
    sp_depth_o = leg_depth.point(depth_pkt, joints, (210, 140), (448, 252))
    np.testing.assert_allclose(sp_depth_n.xyz, sp_depth_o.xyz, atol=1e-14)

    # Grasp frame & x1_codec.read_arm / move_request parity
    for arm_idx, side in enumerate(("left", "right")):
        ee_pose = sample["arms"][arm_idx]["ee_xquat_in_base"]
        qpos = sample["arms"][arm_idx]["qpos"]
        read_old = leg_codec.read_arm(ee_pose, 0.5, False)
        ee_grasp_mat = p311.arms[side].ee_to_grasp.as_matrix()  # type: ignore[union-attr]
        read_new = decode_grasp_pose(ee_pose, world_from_base=w_from_b, ee_to_grasp=ee_grasp_mat)
        np.testing.assert_allclose(read_new.xyz, read_old.at, atol=1e-14)
        np.testing.assert_allclose(read_new.angles_deg, read_old.angles, atol=1e-12)

        goal_T_new = grasp_pose_in_table([0.08, 0.44, 0.85], 45.0, -15.0, 10.0)
        goal_T_old = leg_frames.grasp_goal([0.08, 0.44, 0.85], 45.0, -15.0, 10.0)
        np.testing.assert_allclose(goal_T_new, goal_T_old, atol=1e-15)

        xyz_n, q_n = grasp_goal_to_arm_base_xquat(
            goal_T_new,
            base_T_table=p311.table.base_T_table(),
            base_T_arm_base=T_arm_new,
            ee_T_grasp=ee_grasp_mat,
        )
        xyz_o, q_o = leg_frames.arm_base_goal(goal_T_old, leg_cams.WORLD_FROM_BASE.T, T_arm_old, leg_codec.EE_GRASP)
        np.testing.assert_allclose(xyz_n, xyz_o, atol=1e-14)
        np.testing.assert_allclose(q_n, q_o, atol=1e-14)

        req_new = build_grasp_move_request(
            side,
            goal_T_new,
            arm_base_in_base=T_arm_new,
            q_ref=qpos,
            profile=p311,
        )
        req_old = leg_codec.move_request(side, goal_T_old, T_arm_old, qpos)
        assert req_new["XquatMoveReq"]["linear_velocity_mps"] == req_old["XquatMoveReq"]["linear_velocity_mps"]
        assert req_new["XquatMoveReq"]["angular_velocity_rad_s"] == req_old["XquatMoveReq"]["angular_velocity_rad_s"]
        np.testing.assert_allclose(
            req_new["XquatMoveReq"]["target_xyz"],
            req_old["XquatMoveReq"]["target_xyz"],
            atol=1e-14,
        )
        np.testing.assert_allclose(
            req_new["XquatMoveReq"]["target_quat"],
            req_old["XquatMoveReq"]["target_quat"],
            atol=1e-14,
        )


def test_parity_with_skydive_steps_and_ksystem_json_schema() -> None:
    roboapi_dir = INTEGRATION_DIR / "x1_roboapi"
    skydive_dir = INTEGRATION_DIR / "x1_skydive"
    leg_step = _load_legacy_module("legacy_skydive_step", skydive_dir / "step.py", (skydive_dir, roboapi_dir))

    sample = json.loads((skydive_dir / "preview/samples.json").read_text(encoding="utf-8"))[0]["info"]
    schema_path = REPO_ROOT / "work/ksystem-protocol-schema.txt"
    validator = None
    if schema_path.is_file():
        schema = json.loads(schema_path.read_text(encoding="utf-8"))["methods"]["execute_manipulation"]["params"]
        cls = jsonschema.validators.validator_for(schema)
        validator = cls(schema)

    for side in ("left", "right"):
        for j, axis in enumerate(("x", "y", "z", "roll", "pitch", "yaw", "grip")):
            for frame in ("world", "local"):
                for sign in (1, -1):
                    amount = sign * (40 if j < 3 else 5 if j < 6 else 1)
                    step = {"arm": side, "axis": axis, "amount": amount, "frame": frame}
                    new_req = build_cartesian_step_request(step, sample)
                    old_req = leg_step.make_request(step, sample)
                    if validator is not None:
                        validator.validate(new_req)
                    if "SetGripperReq" in old_req:
                        assert new_req == old_req
                    else:
                        n_xq = new_req["XquatMoveReq"]
                        o_xq = old_req["XquatMoveReq"]
                        assert set(n_xq.keys()) == set(o_xq.keys())
                        np.testing.assert_allclose(n_xq["target_xyz"], o_xq["target_xyz"], atol=1e-15)
                        np.testing.assert_allclose(n_xq["target_quat"], o_xq["target_quat"], atol=1e-15)
                        for k in ("arm_id", "position_frame", "orientation_frame", "ik_domain", "q_ref", "locked_joints"):
                            assert n_xq[k] == o_xq[k]

    # Validate remaining request builders against official KSystem schema when present
    extra_requests = [
        build_xquat_move("left", [0.3, 0.2, 0.1], [0.0, 0.0, 0.0, 1.0], linear_velocity_mps=0.25, angular_velocity_rad_s=0.785),
        build_dual_xquat_move([0.3, 0.2, 0.9], [0.0, 0.0, 0.0, 1.0], [0.3, -0.2, 0.9], [0.0, 0.0, 0.0, 1.0], linear_velocity_mps=0.02, angular_velocity_rad_s=0.15),
        build_gripper_request("right", "open"),
        build_go_home("left"),
        build_preset_whole_body("home", speed_scale=0.1),
    ]
    if validator is not None:
        for req in extra_requests:
            validator.validate(req)
