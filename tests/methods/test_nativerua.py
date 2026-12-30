"""Offline unit, base_link coordinate parity, receipt mapping, and AST tests for ``methods.nativerua``."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation

from x1_core.services import load_services_config, resolve_repo_root

if not load_services_config().nativerua_source.exists():
    pytest.skip(
        "Optional third_party/native-rua checkout not present",
        allow_module_level=True,
    )

from methods.nativerua.replay import (
    brief_state,
    feedback,
    image_hints,
    invoke,
    prior,
)
from methods.nativerua.x1_backend import X1Backend, arm_states
from nativerua.adapters.tianji_robot.schema import ReceiptStatus
from x1_core.backend import X1RobotBackend
from x1_core.kinematics.transforms import (
    grasp_goal_to_arm_base_xquat,
    grasp_pose_in_table,
    head_camera_in_base,
    make_transform,
    pose_to_matrix,
    wrist_camera_in_base,
)
from x1_core.profile import load_profile
from x1_core.protocol.native import DispatchRejected


REPO_ROOT = resolve_repo_root()
def _forbidden_literals() -> tuple[str, ...]:
    p311 = load_profile("x1_311_v3")
    p106 = load_profile("x1_106_v2")
    ip_prefix = ".".join(p311.direct_host.split(".")[:2]) + "."
    sock_prefix = str(Path(p311.ssh.socket or "").parent) + "/"
    return (
        ip_prefix,
        sock_prefix,
        p106.controller.token_path,
        p311.controller.token_path,
        p106.machine_id,
        p311.machine_id,
        p311.expected_model_digest,
        "wor" + "k/",
    )


def _sample_rgb_and_obs() -> tuple[dict[str, Image.Image], dict[str, Any], dict[str, Any]]:
    preview_file = REPO_ROOT / "apps" / "control_hub" / "preview" / "samples.json"
    info = json.loads(preview_file.read_text(encoding="utf-8"))[0]["info"]
    head_arr = np.full((252, 448, 3), 30, dtype=np.uint8)
    head_arr[55:80, 185:215] = [230, 25, 25]  # saturated red block
    head_arr[48:72, 148:175] = [25, 60, 230]  # saturated blue block
    images = {
        "head": Image.fromarray(head_arr),
        "left_wrist": Image.new("RGB", (448, 252), (40, 150, 40)),
        "right_wrist": Image.new("RGB", (448, 252), (40, 40, 150)),
    }
    obs = {
        "arms": {
            "left": {
                "base_T_ee_xyz_m_xyzw": list(info["arms"][0]["ee_xquat_in_base"]),
                "opening": 0.75,
                "grasped": False,
                "running": False,
            },
            "right": {
                "base_T_ee_xyz_m_xyzw": list(info["arms"][1]["ee_xquat_in_base"]),
                "opening": 0.25,
                "grasped": True,
                "running": False,
            },
        },
        "joints": list(info["motor_angles_rad"]),
        "sequence": "7925611",
        "image_age_s": {"head": 0.05, "left_wrist": 0.08, "right_wrist": 0.09},
    }
    depth_cal = load_profile("x1_311_v3").load_depth_calibration()["intrinsics"]
    buf = io.BytesIO()
    images["head"].save(buf, format="JPEG")
    pkt = {
        "jpg": np.frombuffer(buf.getvalue(), dtype=np.uint8),
        "mm": np.full((352, 640), 740, dtype=np.uint16),
        "stamp": np.array(12345, dtype=np.int64),
        "intrinsics": np.array(
            [depth_cal["fx"], depth_cal["fy"], depth_cal["cx"], depth_cal["cy"]],
            dtype=np.float64,
        ),
    }
    return images, obs, pkt


def test_nativerua_capture_raw_base_link_camera_and_tcp_conventions() -> None:
    profile = load_profile("x1_311_v3")
    images, obs, _ = _sample_rgb_and_obs()
    backend = X1Backend(profile, live=False, sample=(images, obs))
    assert backend.depth is None  # NativeRUA uses RGB-only observations

    raw = backend.capture_raw()
    cal = profile.load_camera_calibration()
    assert raw.calib_rev == f"{profile.machine_id}/{cal['extrinsics']['updated_at']}"

    # Verify T_base_cam == inv(WORLD_FROM_BASE) @ cam.world_T_camera == direct base_link extrinsics
    expected_head = head_camera_in_base(
        obs["joints"], backend.chain, cal["extrinsics"]["head"]
    )
    expected_left = wrist_camera_in_base(
        obs["arms"]["left"]["base_T_ee_xyz_m_xyzw"], cal["extrinsics"]["left_hand"]
    )
    np.testing.assert_allclose(
        np.asarray(raw.calibs["head"].T_base_cam), expected_head, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(raw.calibs["left_wrist"].T_base_cam), expected_left, atol=1e-12
    )

    # Verify arm_states TCP xyz/rpy in base_link and 0.08 * opening width fallback
    arms = arm_states(obs, chain=backend.chain)
    left_pose = obs["arms"]["left"]["base_T_ee_xyz_m_xyzw"]
    np.testing.assert_allclose(arms["left"].tcp_xyz, left_pose[:3], atol=1e-12)
    np.testing.assert_allclose(
        arms["left"].tcp_rpy_deg,
        Rotation.from_quat(left_pose[3:]).as_euler("xyz", degrees=True),
        atol=1e-12,
    )
    assert arms["left"].gripper_width_m == pytest.approx(0.08 * 0.75)
    assert arms["right"].holding is True


def test_nativerua_execute_command_target_xyz_parity_and_receipt_mapping() -> None:
    profile = load_profile("x1_311_v3")
    images, obs, _ = _sample_rgb_and_obs()
    preview_info = json.loads(
        (REPO_ROOT / "apps" / "control_hub" / "preview" / "samples.json").read_text(
            encoding="utf-8"
        )
    )[0]["info"]

    # 1. Read-only / dry-run / contact_expected rejections without physical connection
    ro_backend = X1Backend(profile, live=False, sample=(images, obs))
    status, reason, _, _ = ro_backend.execute_command(
        SimpleNamespace(
            arm="left",
            action="move_tcp",
            contact_expected=True,
            rpy_deg=None,
            dry_run=False,
        ),
        [0.35, 0.20, 0.85],
    )
    assert status == ReceiptStatus.REJECTED and "torque-probe" in (reason or "")

    target_base_xyz = [0.38, 0.22, 0.86]
    status, reason, payload, _ = ro_backend.execute_command(
        SimpleNamespace(
            arm="left",
            action="move_tcp",
            contact_expected=False,
            rpy_deg=None,
            dry_run=False,
        ),
        target_base_xyz,
    )
    assert status == ReceiptStatus.REJECTED and reason == "read-only observation"

    # Verify exact target_xyz conversion when rpy_deg is None:
    # goal = grasp_pose_in_table(WORLD_FROM_BASE[:3,:3] @ xyz, *state.angles)
    req_no_rpy = payload["request"]["XquatMoveReq"]
    w_T_b = profile.table.world_from_base()
    ee_grasp = profile.arms["left"].ee_to_grasp.as_matrix()  # type: ignore[union-attr]
    backend_arm_base = ro_backend.chain.forward_transform(
        "arm_base_link", obs["joints"], parent_frame="base_link"
    )
    expected_goal_no_rpy = grasp_pose_in_table(
        w_T_b[:3, :3] @ np.asarray(target_base_xyz),
        *ro_backend.state().left.angles,
    )
    exp_xyz, exp_quat = grasp_goal_to_arm_base_xquat(
        expected_goal_no_rpy,
        base_T_table=profile.table.base_T_table(),
        base_T_arm_base=backend_arm_base,
        ee_T_grasp=ee_grasp,
    )
    np.testing.assert_allclose(req_no_rpy["target_xyz"], exp_xyz, atol=1e-12)
    np.testing.assert_allclose(req_no_rpy["target_quat"], exp_quat, atol=1e-12)

    # Verify exact target_xyz + rpy_deg conversion when rpy_deg is specified:
    # goal = WORLD_FROM_BASE @ make_transform(R_xyz(rpy_deg), xyz) @ EE_GRASP
    rpy_deg = [10.0, 75.0, -20.0]
    _, _, payload_rpy, _ = ro_backend.execute_command(
        SimpleNamespace(
            arm="left",
            action="move_tcp",
            contact_expected=False,
            rpy_deg=rpy_deg,
            dry_run=True,
        ),
        target_base_xyz,
    )
    req_rpy = payload_rpy["request"]["XquatMoveReq"]
    rot_mat = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
    expected_goal_rpy = w_T_b @ make_transform(rot_mat, target_base_xyz) @ ee_grasp
    exp_xyz_r, exp_quat_r = grasp_goal_to_arm_base_xquat(
        expected_goal_rpy,
        base_T_table=profile.table.base_T_table(),
        base_T_arm_base=backend_arm_base,
        ee_T_grasp=ee_grasp,
    )
    np.testing.assert_allclose(req_rpy["target_xyz"], exp_xyz_r, atol=1e-12)
    np.testing.assert_allclose(req_rpy["target_quat"], exp_quat_r, atol=1e-12)
    # Note: in base_link, base_T_arm @ arm_T_ee == make_transform(rot_mat, target_base_xyz)!
    ee_in_base = backend_arm_base @ pose_to_matrix(
        [*req_rpy["target_xyz"], *req_rpy["target_quat"]]
    )
    np.testing.assert_allclose(
        ee_in_base, make_transform(rot_mat, target_base_xyz), atol=1e-12
    )

    # 2. Live execution receipt status mapping (COMPLETED, PROTECTIVE_STOP, REJECTED, OUTCOME_UNKNOWN, GoHomeReq)
    outcome_mode = {"kind": "ok"}
    sent_packets: list[dict[str, Any]] = []

    class FakeClient:
        def request(self, method: str, params: Any = None, **_kw: Any) -> Any:
            if method == "get_status":
                return {"hold_requested": False, "cancel_requested": False}
            if method == "get_robot_info":
                return preview_info
            if method == "execute_manipulation":
                sent_packets.append(dict(params))
                if outcome_mode["kind"] == "dispatch_rejected":
                    raise DispatchRejected("not idle")
                if outcome_mode["kind"] == "protective":
                    return {
                        "result": {
                            "status": 1,
                            "stage": "execution",
                            "execution_ids": ["e1"],
                            "resources": [
                                {
                                    "resource": "left_arm",
                                    "status": 1,
                                    "stopped_by_force": True,
                                    "terminal_reason": "force_limit",
                                }
                            ],
                        }
                    }
                if outcome_mode["kind"] == "not_executed":
                    return {
                        "result": {
                            "status": 1,
                            "stage": "terminal_validation",
                            "code": "target_unreachable",
                            "execution_ids": [],
                            "resources": [],
                        }
                    }
                if outcome_mode["kind"] == "unknown":
                    return {
                        "result": {
                            "status": 1,
                            "stage": "execution",
                            "code": "interrupted",
                            "execution_ids": ["e2"],
                            "resources": [],
                        }
                    }
                return {
                    "result": {
                        "status": 0,
                        "stage": "completed",
                        "execution_ids": ["e0"],
                        "resources": [{"resource": "left_arm", "status": 0, "target_reached": True}],
                    }
                }
            raise AssertionError(method)

    fake_pair = SimpleNamespace(
        boot="b1",
        stop=SimpleNamespace(healthy=True),
        action=SimpleNamespace(lock=threading.Lock(), client=FakeClient()),
        cancel=lambda **_kw: None,
        close=lambda: None,
    )
    fake_monitor = SimpleNamespace(observe=lambda **_kw: (images, obs))
    with X1Backend(
        profile,
        live=True,
        monitor_client=fake_monitor,  # type: ignore[arg-type]
        control_pair_factory=lambda _p: fake_pair,  # type: ignore[arg-type]
    ) as live_backend:
        st, _, _, snap_after = live_backend.execute_command(
            SimpleNamespace(
                arm="left",
                action="home",
                contact_expected=False,
                rpy_deg=None,
                dry_run=False,
            ),
            None,
        )
        assert st == ReceiptStatus.COMPLETED and snap_after is not None
        assert "GoHomeReq" in sent_packets[-1]

        outcome_mode["kind"] = "protective"
        st, reason, _, _ = live_backend.execute_command(
            SimpleNamespace(
                arm="left",
                action="move_path",
                waypoints_offsets=[(0.0, 0.0, 0.01)],
                contact_expected=False,
                rpy_deg=None,
                dry_run=False,
            ),
            target_base_xyz,
        )
        assert st == ReceiptStatus.PROTECTIVE_STOP and reason == "force_limit"

        outcome_mode["kind"] = "not_executed"
        st, reason, _, _ = live_backend.execute_command(
            SimpleNamespace(
                arm="left",
                action="move_tcp",
                contact_expected=False,
                rpy_deg=None,
                dry_run=False,
            ),
            target_base_xyz,
        )
        assert st == ReceiptStatus.REJECTED and reason == "target_unreachable"

        outcome_mode["kind"] = "unknown"
        st, reason, _, _ = live_backend.execute_command(
            SimpleNamespace(
                arm="left",
                action="move_tcp",
                contact_expected=False,
                rpy_deg=None,
                dry_run=False,
            ),
            target_base_xyz,
        )
        assert st == ReceiptStatus.OUTCOME_UNKNOWN and reason == "interrupted"

        outcome_mode["kind"] = "dispatch_rejected"
        st, reason, _, _ = live_backend.execute_command(
            SimpleNamespace(
                arm="right",
                action="gripper",
                gripper_opening=1.0,
                contact_expected=False,
                dry_run=False,
            ),
            None,
        )
        assert st == ReceiptStatus.REJECTED and reason == "not idle"


def test_nativerua_replay_helpers_without_cross_method_imports() -> None:
    profile = load_profile("x1_311_v3")
    sample_data = _sample_rgb_and_obs()
    robot = X1RobotBackend(profile, live=False, sample=sample_data)

    hints = image_hints(robot.image("head"))
    assert len(hints) >= 2
    assert all({"pixel", "box_xywh", "rgb"} == set(h) for h in hints)

    state_summary = brief_state(robot)
    assert set(state_summary) == {"left", "right"}

    meas_res, patch = invoke(
        robot, "measure", {"x": 200, "y": 68}, live=False
    )
    assert "surface_xyz_m" in meas_res and patch is not None
    assert "surface_xyz_m" in feedback("measure", meas_res)

    move_res, move_patch = invoke(
        robot,
        "goto",
        {"arm": "left", "x": 0.2, "y": 0.3, "z": 0.85},
        live=False,
    )
    assert move_patch is None
    assert feedback("goto", move_res) == {"executed": False, "preview": True}

    events = [
        {"tool": "look", "arguments": '{"x":100,"y":100}', "sequence": "1"},
        {"model_feedback": {"head_crop_xyxy": [20, 40, 180, 160]}},
        {"tool": "goto", "arguments": "{}", "sequence": "2"},
    ]
    hist = prior(events, "2")
    assert len(hist) == 2


def test_nativerua_ast_zero_riemann_imports_and_zero_hardcoding() -> None:
    forbidden_methods = {"riemann", "roboapi", "ora", "pear"}
    for path in sorted((REPO_ROOT / "methods" / "nativerua").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        assert "sys.path" not in source, f"sys.path hack in {path}"
        assert "riemann" not in [
            alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        ]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    assert parts[0] not in {"apps", "integration"}, f"{path}: {alias.name}"
                    if parts[0] == "methods" and len(parts) > 1:
                        assert parts[1] not in forbidden_methods, f"{path}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                assert parts[0] not in {"apps", "integration"}, f"{path}: {node.module}"
                if parts[0] == "methods" and len(parts) > 1:
                    assert parts[1] not in forbidden_methods, f"{path}: {node.module}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for bad in _forbidden_literals():
                    assert bad not in node.value, f"Hardcoded {bad!r} in {path}:{node.lineno}"
