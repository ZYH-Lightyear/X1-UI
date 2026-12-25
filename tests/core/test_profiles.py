"""Unit tests for x1_core.profile configuration loading, env overrides, and validation."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from x1_core.profile import (
    ENV_CONFIG_DIR,
    ENV_ROBOT,
    ENV_SSH_HOST,
    ENV_SSH_SOCKET,
    load_ksystem_schema,
    load_profile,
    profile_from_dict,
    resolve_configs_root,
)


def test_load_v2_and_v3_profiles_by_id() -> None:
    p106 = load_profile("x1_106_v2", env={})
    p311 = load_profile("x1_311_v3", env={})

    assert p106.machine_id == "robot-106-hq"
    assert p106.model_name == "HB100s_v1_26w32_2d"
    assert p106.expected_model_digest == "f11c7f2e0989174239458fd713b5ade366df1ae1bcd71ac82c3ab74de8f712d5"
    assert p106.ssh.host == "root@192.168.88.30"
    assert p106.direct_host == "192.168.88.30"
    assert p106.controller.token_path == "/userdata/manipulation/token"
    assert p106.controller.app_port == 8989
    assert p106.controller.app_runtime_config_path == "/userdata/ksystem/current/configs/common/runtime.toml"
    assert p106.gripper_command_policy.mode == "binary_close_biased"
    assert p106.gripper_command_policy.open_threshold == 0.9
    assert p106.motion.linear_velocity_mps == 0.02
    assert p106.motion.angular_velocity_rad_s == 0.15

    assert p311.machine_id == "robot-311-hq"
    assert p311.model_name == "HB200s_v3_26w42_3d"
    assert p311.expected_model_digest == "49bec1ee079e86ef55d2a95f97cd960da559f3ed4a1a6e0d68836b049beaef67"
    assert p311.ssh.host == "root@192.168.80.99"
    assert p311.direct_host == "192.168.80.99"
    assert p311.controller.token_path == "/fcali/manipulation/auth/token"
    assert p311.table.table_z_m == 0.75
    assert p311.motion.linear_velocity_mps == 0.25
    assert p311.motion.angular_velocity_rad_s == 0.785
    assert p311.arms["left"].ee_to_grasp is not None
    expected_ee_grasp = np.array(
        [[0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    np.testing.assert_array_equal(p311.arms["left"].ee_to_grasp.as_matrix(), expected_ee_grasp)
    np.testing.assert_array_equal(p311.arms["right"].ee_to_grasp.as_matrix(), expected_ee_grasp)


def test_env_and_cli_overrides() -> None:
    env = {
        ENV_ROBOT: "x1_311_v3",
        ENV_SSH_HOST: "root@10.0.0.42",
        ENV_SSH_SOCKET: "",
    }
    prof = load_profile(env=env)
    assert prof.profile_id == "x1_311_v3"
    assert prof.ssh.host == "root@10.0.0.42"
    assert prof.direct_host == "10.0.0.42"
    assert prof.ssh.socket is None

    prof_cli = load_profile(
        "x1_106_v2",
        ssh_host="operator@192.168.1.50",
        ssh_socket="/tmp/custom.sock",
        env=env,
    )
    assert prof_cli.profile_id == "x1_106_v2"
    assert prof_cli.ssh.host == "operator@192.168.1.50"
    assert prof_cli.ssh.socket == "/tmp/custom.sock"


def test_load_referenced_calibrations_and_chains() -> None:
    p106 = load_profile("x1_106_v2", env={})
    chain_106 = p106.load_kinematic_chain_data()
    assert chain_106["model_name"] == "HB100s_v1_26w32_2d"
    assert len(chain_106["joints"]) == 22

    p311 = load_profile("x1_311_v3", env={})
    chain_311 = p311.load_kinematic_chain_data()
    assert chain_311["model_name"] == "HB200s_v3_26w42_3d"
    assert len(chain_311["joints"]) == 36
    cam_cal = p311.load_camera_calibration()
    assert cam_cal["machine_id"] == "robot-311-hq"
    assert set(cam_cal["intrinsics"]) == {"head", "left_wrist", "right_wrist"}
    depth_cal = p311.load_depth_calibration()
    assert depth_cal["machine_id"] == "robot-311-hq"
    assert depth_cal["size_wh"] == [640, 352]


def test_fail_fast_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No robot profile specified"):
        load_profile(None, env={})

    with pytest.raises(ValueError, match="Unknown robot profile"):
        load_profile("nonexistent_robot_profile", env={})

    raw_path = resolve_configs_root({}) / "robots" / "x1_106_v2.json"
    base_data = json.loads(raw_path.read_text(encoding="utf-8"))

    # Bad digest
    bad_digest = copy.deepcopy(base_data)
    bad_digest["expected_model_digest"] = "short_digest"
    with pytest.raises(ValueError, match="expected_model_digest"):
        profile_from_dict(bad_digest, base_dir=raw_path.parent, env={})

    # Non-unit quaternion
    bad_quat = copy.deepcopy(base_data)
    bad_quat["arms"]["left"]["flange_to_ee_xyzw"] = [0, 0, 0, 0, 0, 0, 2.0]
    with pytest.raises(ValueError, match="unit XYZW quaternion"):
        profile_from_dict(bad_quat, base_dir=raw_path.parent, env={})

    # Non-monotonic gripper knots
    bad_grip = copy.deepcopy(base_data)
    bad_grip["grippers"]["left"]["native_values"] = [100.0, 0.0]
    with pytest.raises(ValueError, match="strictly increase"):
        profile_from_dict(bad_grip, base_dir=raw_path.parent, env={})

    # Invalid workspace interval
    bad_ws = copy.deepcopy(base_data)
    bad_ws["motion"]["workspace_base_m"] = [[0.5, 0.2], [-0.5, 0.5], [0.0, 1.0]]
    with pytest.raises(ValueError, match="Invalid workspace interval"):
        profile_from_dict(bad_ws, base_dir=raw_path.parent, env={})

    # Missing calibration file on disk
    bad_cal = copy.deepcopy(base_data)
    bad_cal["calibrations"]["camera_calibration_path"] = str(tmp_path / "missing_cam.json")
    with pytest.raises(ValueError, match="does not exist"):
        profile_from_dict(bad_cal, base_dir=raw_path.parent, env={})

    # Incomplete commissioning rejected when motion commissioning is enforced
    p106 = load_profile("x1_106_v2", env={})
    with pytest.raises(ValueError, match="Commissioning incomplete"):
        p106.validate_for_commissioned_motion()


def test_load_tracked_ksystem_schema_and_top_level_exports(tmp_path: Path) -> None:
    import x1_core

    schema = load_ksystem_schema(env={})
    assert "execute_manipulation" in schema["methods"]
    assert "params" in schema["methods"]["execute_manipulation"]

    # Missing schema file fails hard instead of silently skipping
    with pytest.raises(ValueError, match="Tracked KSystem protocol schema not found"):
        load_ksystem_schema(env={ENV_CONFIG_DIR: str(tmp_path)})

    # Top-level lazy PEP 562 re-exports resolve cleanly
    assert x1_core.load_ksystem_schema is load_ksystem_schema
    assert x1_core.load_profile is load_profile
    assert hasattr(x1_core, "ControlChannel")
    assert hasattr(x1_core, "DirectControlPair")
    assert hasattr(x1_core, "StateFeed")

