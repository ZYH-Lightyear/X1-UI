"""Typed, validated robot hardware profiles and configuration loaders.

All hardware/deployment differences (robot IPs, SSH sockets, KSystem token paths,
model digests, kinematic chains, camera intrinsics/extrinsics, flange/EE/grasp
transforms, gripper ranges, and motion limits) live in structured JSON files
under ``configs/robots/`` and are validated here on load.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


ENV_ROBOT = "X1_ROBOT"
ENV_CONFIG_DIR = "X1_CONFIG_DIR"
ENV_SSH_HOST = "X1_SSH_HOST"
ENV_SSH_SOCKET = "X1_SSH_SOCKET"


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected non-empty string for {field_name!r}")
    return value.strip()


def _require_positive_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected numeric value for {field_name!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"Expected finite positive number for {field_name!r}")
    return fval


def _require_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Expected positive integer for {field_name!r}")
    return value


def _require_finite_tuple(values: Any, length: int, field_name: str) -> tuple[float, ...]:
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise ValueError(f"Expected {length}-element numeric sequence for {field_name!r}")
    out: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"Expected numeric element in {field_name!r}")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite numeric value in {field_name!r}")
        out.append(fval)
    return tuple(out)


def _validate_pose7_tuple(values: Any, field_name: str) -> tuple[float, ...]:
    pose = _require_finite_tuple(values, 7, field_name)
    norm = math.sqrt(sum(c * c for c in pose[3:]))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError(f"Expected unit XYZW quaternion in {field_name!r}, got norm={norm:.6f}")
    return pose


def _validate_rotation_matrix_tuple(
    matrix_like: Any,
    field_name: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    if not isinstance(matrix_like, (list, tuple)) or len(matrix_like) != 3:
        raise ValueError(f"Expected 3x3 rotation matrix for {field_name!r}")
    rows = tuple(_require_finite_tuple(row, 3, field_name) for row in matrix_like)
    mat = np.asarray(rows, dtype=float)
    orth_err = float(np.max(np.abs(mat.T @ mat - np.eye(3))))
    det = float(np.linalg.det(mat))
    if orth_err > 1e-3 or abs(det - 1.0) > 1e-3:
        raise ValueError(
            f"Expected proper 3x3 rotation matrix in {field_name!r} (orth_err={orth_err:.2e}, det={det:.6f})"
        )
    return (
        (rows[0][0], rows[0][1], rows[0][2]),
        (rows[1][0], rows[1][1], rows[1][2]),
        (rows[2][0], rows[2][1], rows[2][2]),
    )


@dataclass(frozen=True)
class SSHSettings:
    host: str
    socket: str | None = None
    handcam_jump_host: str = "handcam"
    connect_timeout_s: int = 8
    server_alive_interval_s: int = 10
    server_alive_count_max: int = 2

    def __post_init__(self) -> None:
        host = _require_non_empty_str(self.host, "ssh.host")
        if any(ch in host for ch in " \t\r\n"):
            raise ValueError("ssh.host must not contain whitespace")
        if self.socket is not None and not isinstance(self.socket, str):
            raise ValueError("ssh.socket must be a string or None")
        _require_non_empty_str(self.handcam_jump_host, "ssh.handcam_jump_host")
        _require_positive_int(self.connect_timeout_s, "ssh.connect_timeout_s")
        _require_positive_int(self.server_alive_interval_s, "ssh.server_alive_interval_s")
        _require_positive_int(self.server_alive_count_max, "ssh.server_alive_count_max")

    @property
    def hostname(self) -> str:
        """Extract target host/IP without ``user@`` prefix for direct WebSocket links."""
        return self.host.rsplit("@", 1)[-1]


@dataclass(frozen=True)
class ControllerSettings:
    loopback_host: str
    manipulation_port: int
    manipulation_ws_path: str
    token_path: str
    app_port: int | None = None
    app_ws_path: str = "/"
    app_runtime_config_path: str | None = None
    camera_python_path: str = "/usr/app/python"

    def __post_init__(self) -> None:
        _require_non_empty_str(self.loopback_host, "controller.loopback_host")
        if not (1 <= _require_positive_int(self.manipulation_port, "controller.manipulation_port") <= 65535):
            raise ValueError("controller.manipulation_port out of range")
        ws_path = _require_non_empty_str(self.manipulation_ws_path, "controller.manipulation_ws_path")
        if not ws_path.startswith("/"):
            raise ValueError("controller.manipulation_ws_path must start with '/'")
        token_path = _require_non_empty_str(self.token_path, "controller.token_path")
        if not token_path.startswith("/"):
            raise ValueError("controller.token_path must be an absolute onboard path")
        if self.app_port is not None:
            if not (1 <= _require_positive_int(self.app_port, "controller.app_port") <= 65535):
                raise ValueError("controller.app_port out of range")
        app_ws = _require_non_empty_str(self.app_ws_path, "controller.app_ws_path")
        if not app_ws.startswith("/"):
            raise ValueError("controller.app_ws_path must start with '/'")
        if self.app_runtime_config_path is not None:
            cfg_path = _require_non_empty_str(
                self.app_runtime_config_path, "controller.app_runtime_config_path"
            )
            if not cfg_path.startswith("/"):
                raise ValueError("controller.app_runtime_config_path must be an absolute onboard path")
        _require_non_empty_str(self.camera_python_path, "controller.camera_python_path")


@dataclass(frozen=True)
class CameraSettings:
    pairs: dict[str, dict[str, int]]
    transport_width: int = 640
    transport_fps: float = 5.5
    sync_max_delta_ns: int = 2_000_000
    warmup_frames: int = 15
    capture_max_age_s: float = 0.5
    state_max_age_s: float = 1.0
    camera_max_age_s: float = 1.0
    max_observation_skew_s: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.pairs, dict) or set(self.pairs) != {"head", "hands"}:
            raise ValueError("cameras.pairs must define 'head' and 'hands'")
        if set(self.pairs["head"]) != {"ego"} or set(self.pairs["hands"]) != {"left", "right"}:
            raise ValueError("cameras.pairs must define head.ego, hands.left, and hands.right")
        for board_map in self.pairs.values():
            for pair_id in board_map.values():
                if isinstance(pair_id, bool) or not isinstance(pair_id, int) or pair_id < 0:
                    raise ValueError("Camera pair IDs must be non-negative integers")
        if not (1 <= _require_positive_int(self.transport_width, "cameras.transport_width") <= 1920):
            raise ValueError("cameras.transport_width must be within 1..1920")
        fps = _require_positive_float(self.transport_fps, "cameras.transport_fps")
        if fps > 60.0:
            raise ValueError("cameras.transport_fps must be <= 60")
        _require_positive_int(self.sync_max_delta_ns, "cameras.sync_max_delta_ns")
        if isinstance(self.warmup_frames, bool) or not isinstance(self.warmup_frames, int) or self.warmup_frames < 0:
            raise ValueError("cameras.warmup_frames must be a non-negative integer")
        _require_positive_float(self.capture_max_age_s, "cameras.capture_max_age_s")
        _require_positive_float(self.state_max_age_s, "cameras.state_max_age_s")
        _require_positive_float(self.camera_max_age_s, "cameras.camera_max_age_s")
        _require_positive_float(self.max_observation_skew_s, "cameras.max_observation_skew_s")


@dataclass(frozen=True)
class CalibrationPaths:
    kinematic_chain_path: Path | None = None
    camera_calibration_path: Path | None = None
    depth_calibration_path: Path | None = None

    def __post_init__(self) -> None:
        for field_name, path in (
            ("calibrations.kinematic_chain_path", self.kinematic_chain_path),
            ("calibrations.camera_calibration_path", self.camera_calibration_path),
            ("calibrations.depth_calibration_path", self.depth_calibration_path),
        ):
            if path is not None and not path.is_file():
                raise ValueError(f"Referenced calibration/model file does not exist for {field_name}: {path}")


@dataclass(frozen=True)
class TableSettings:
    table_z_m: float | None
    origin_in_base_xyz: tuple[float, float, float]
    base_r_table: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]

    def __post_init__(self) -> None:
        if self.table_z_m is not None:
            if isinstance(self.table_z_m, bool) or not isinstance(self.table_z_m, (int, float)):
                raise ValueError("table.table_z_m must be numeric or None")
            if not math.isfinite(float(self.table_z_m)):
                raise ValueError("table.table_z_m must be finite")
        _require_finite_tuple(self.origin_in_base_xyz, 3, "table.origin_in_base_xyz")
        _validate_rotation_matrix_tuple(self.base_r_table, "table.base_r_table")

    def base_T_table(self) -> np.ndarray:
        mat = np.eye(4, dtype=float)
        mat[:3, :3] = np.asarray(self.base_r_table, dtype=float)
        mat[:3, 3] = np.asarray(self.origin_in_base_xyz, dtype=float)
        return mat

    def world_from_base(self) -> np.ndarray:
        return np.linalg.inv(self.base_T_table())


@dataclass(frozen=True)
class RigidTransformSpec:
    """Rigid SE(3) transform represented either by exact 3x3 rotation or XYZW quaternion."""

    translation: tuple[float, float, float]
    rotation: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ] | None = None
    quat_xyzw: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        _require_finite_tuple(self.translation, 3, "RigidTransformSpec.translation")
        if (self.rotation is None) == (self.quat_xyzw is None):
            raise ValueError("RigidTransformSpec requires exactly one of rotation or quat_xyzw")
        if self.rotation is not None:
            _validate_rotation_matrix_tuple(self.rotation, "RigidTransformSpec.rotation")
        if self.quat_xyzw is not None:
            q = _require_finite_tuple(self.quat_xyzw, 4, "RigidTransformSpec.quat_xyzw")
            if abs(math.sqrt(sum(c * c for c in q)) - 1.0) > 1e-3:
                raise ValueError("RigidTransformSpec.quat_xyzw must be a unit quaternion")

    @classmethod
    def from_raw(cls, raw: Any, field_name: str) -> RigidTransformSpec:
        if isinstance(raw, (list, tuple)):
            pose = _validate_pose7_tuple(raw, field_name)
            return cls(
                translation=(pose[0], pose[1], pose[2]),
                quat_xyzw=(pose[3], pose[4], pose[5], pose[6]),
            )
        if isinstance(raw, Mapping):
            t_raw = _require_finite_tuple(raw.get("translation"), 3, f"{field_name}.translation")
            translation = (t_raw[0], t_raw[1], t_raw[2])
            if "rotation" in raw and raw["rotation"] is not None:
                rot = _validate_rotation_matrix_tuple(raw["rotation"], f"{field_name}.rotation")
                return cls(translation=translation, rotation=rot)
            if "quat_xyzw" in raw and raw["quat_xyzw"] is not None:
                q_raw = _require_finite_tuple(raw["quat_xyzw"], 4, f"{field_name}.quat_xyzw")
                return cls(
                    translation=translation,
                    quat_xyzw=(q_raw[0], q_raw[1], q_raw[2], q_raw[3]),
                )
        raise ValueError(f"Unsupported rigid transform specification for {field_name!r}")

    def as_matrix(self) -> np.ndarray:
        mat = np.eye(4, dtype=float)
        mat[:3, 3] = np.asarray(self.translation, dtype=float)
        if self.rotation is not None:
            mat[:3, :3] = np.asarray(self.rotation, dtype=float)
        else:
            assert self.quat_xyzw is not None
            mat[:3, :3] = Rotation.from_quat(self.quat_xyzw).as_matrix()
        return mat

    def as_pose7(self) -> list[float]:
        if self.quat_xyzw is not None:
            q = np.asarray(self.quat_xyzw, dtype=float)
            q = q / np.linalg.norm(q)
            return [*self.translation, *q.tolist()]
        mat = self.as_matrix()
        return [*self.translation, *Rotation.from_matrix(mat[:3, :3]).as_quat().tolist()]


@dataclass(frozen=True)
class ArmConfig:
    arm_id: int
    flange_frame: str
    ee_frame: str
    base_in_native_xyzw: tuple[float, ...]
    flange_to_ee_xyzw: tuple[float, ...]
    ee_to_grasp: RigidTransformSpec | None = None

    def __post_init__(self) -> None:
        if self.arm_id not in (0, 1):
            raise ValueError(f"ArmConfig.arm_id must be 0 or 1, got {self.arm_id!r}")
        _require_non_empty_str(self.flange_frame, "ArmConfig.flange_frame")
        _require_non_empty_str(self.ee_frame, "ArmConfig.ee_frame")
        _validate_pose7_tuple(self.base_in_native_xyzw, "ArmConfig.base_in_native_xyzw")
        _validate_pose7_tuple(self.flange_to_ee_xyzw, "ArmConfig.flange_to_ee_xyzw")


@dataclass(frozen=True)
class GripperConfig:
    arm_id: int
    native_values: tuple[float, ...]
    openings: tuple[float, ...]
    unit: str
    default_timeout_s: float = 3.0
    max_current: float | None = None

    def __post_init__(self) -> None:
        if self.arm_id not in (0, 1):
            raise ValueError(f"GripperConfig.arm_id must be 0 or 1, got {self.arm_id!r}")
        if len(self.native_values) < 2 or len(self.native_values) != len(self.openings):
            raise ValueError("GripperConfig requires >=2 matching native_values and openings knots")
        native = np.asarray(
            _require_finite_tuple(self.native_values, len(self.native_values), "GripperConfig.native_values"),
            dtype=float,
        )
        opening = np.asarray(
            _require_finite_tuple(self.openings, len(self.openings), "GripperConfig.openings"),
            dtype=float,
        )
        if not np.all(np.diff(native) > 0):
            raise ValueError("Native gripper knots must strictly increase")
        diffs = np.diff(opening)
        if not (np.all(diffs > 0) or np.all(diffs < 0)) or set((float(opening[0]), float(opening[-1]))) != {0.0, 1.0}:
            raise ValueError("Opening knots must be strictly monotonic from 0 to 1 or 1 to 0")
        _require_non_empty_str(self.unit, "GripperConfig.unit")
        _require_positive_float(self.default_timeout_s, "GripperConfig.default_timeout_s")
        if self.max_current is not None:
            _require_positive_float(self.max_current, "GripperConfig.max_current")


@dataclass(frozen=True)
class GripperCommandPolicy:
    mode: str = "continuous"
    open_threshold: float = 0.9

    def __post_init__(self) -> None:
        if self.mode not in ("continuous", "binary_close_biased"):
            raise ValueError(f"Unsupported gripper command policy mode: {self.mode!r}")
        thresh = _require_positive_float(self.open_threshold, "GripperCommandPolicy.open_threshold")
        if thresh > 1.0:
            raise ValueError("GripperCommandPolicy.open_threshold must lie within (0, 1]")


@dataclass(frozen=True)
class MotionLimits:
    control_hz: float
    max_rows: int
    linear_velocity_mps: float
    angular_velocity_rad_s: float
    max_row_translation_m: float
    max_row_rotation_rad: float
    max_block_translation_m: float
    max_block_rotation_rad: float
    max_step_translation_m: float
    max_step_rotation_rad: float
    workspace_base_m: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ] | None = None

    def __post_init__(self) -> None:
        hz = _require_positive_float(self.control_hz, "motion.control_hz")
        if hz > 100.0:
            raise ValueError("motion.control_hz must be <= 100")
        rows = _require_positive_int(self.max_rows, "motion.max_rows")
        if rows > 120:
            raise ValueError("motion.max_rows must be within 1..120")
        for key in (
            "linear_velocity_mps",
            "angular_velocity_rad_s",
            "max_row_translation_m",
            "max_row_rotation_rad",
            "max_block_translation_m",
            "max_block_rotation_rad",
            "max_step_translation_m",
            "max_step_rotation_rad",
        ):
            _require_positive_float(getattr(self, key), f"motion.{key}")
        if self.workspace_base_m is not None:
            if len(self.workspace_base_m) != 3:
                raise ValueError("motion.workspace_base_m must contain 3 [min, max] intervals")
            for idx, interval in enumerate(self.workspace_base_m):
                lo, hi = _require_finite_tuple(interval, 2, f"motion.workspace_base_m[{idx}]")
                if lo >= hi:
                    raise ValueError(f"Invalid workspace interval [{lo}, {hi}] at axis {idx}")


@dataclass(frozen=True)
class CommissioningStatus:
    geometry_verified: bool
    gripper_mapping_verified: bool
    camera_mapping_verified: bool

    def __post_init__(self) -> None:
        for key in ("geometry_verified", "gripper_mapping_verified", "camera_mapping_verified"):
            if not isinstance(getattr(self, key), bool):
                raise ValueError(f"commissioning.{key} must be a boolean")


@dataclass(frozen=True)
class RobotProfile:
    profile_id: str
    machine_id: str
    model_name: str
    expected_model_digest: str
    model_urdf_sha256: str | None
    motor_count: int
    ssh: SSHSettings
    controller: ControllerSettings
    cameras: CameraSettings
    calibrations: CalibrationPaths
    table: TableSettings
    arms: dict[str, ArmConfig]
    grippers: dict[str, GripperConfig]
    gripper_command_policy: GripperCommandPolicy
    motion: MotionLimits
    commissioning: CommissioningStatus
    lifecycle: dict[str, list[dict[str, Any]] | None]
    source_path: Path | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.profile_id, "profile_id")
        _require_non_empty_str(self.machine_id, "machine_id")
        _require_non_empty_str(self.model_name, "model_name")
        digest = _require_non_empty_str(self.expected_model_digest, "expected_model_digest")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("expected_model_digest must be a 64-character lowercase SHA-256 hex digest")
        if self.model_urdf_sha256 is not None:
            urdf_sha = _require_non_empty_str(self.model_urdf_sha256, "model_urdf_sha256")
            if len(urdf_sha) != 64 or any(c not in "0123456789abcdef" for c in urdf_sha):
                raise ValueError("model_urdf_sha256 must be a 64-character lowercase SHA-256 hex digest")
        _require_positive_int(self.motor_count, "motor_count")
        if set(self.arms) != {"left", "right"}:
            raise ValueError("RobotProfile.arms must contain exactly 'left' and 'right'")
        if self.arms["left"].arm_id != 0 or self.arms["right"].arm_id != 1:
            raise ValueError("RobotProfile.arms must map left->0 and right->1")
        if set(self.grippers) != {"left", "right"}:
            raise ValueError("RobotProfile.grippers must contain exactly 'left' and 'right'")
        if self.grippers["left"].arm_id != 0 or self.grippers["right"].arm_id != 1:
            raise ValueError("RobotProfile.grippers must map left->0 and right->1")
        if set(self.lifecycle) != {"start", "home", "stop"}:
            raise ValueError("RobotProfile.lifecycle must define 'start', 'home', and 'stop'")
        self._validate_lifecycle_recipes(require_complete=False)

    def _validate_lifecycle_recipes(self, *, require_complete: bool) -> None:
        allowed_variants = {"PresetWholeBodyMoveReq", "EnableArmReq", "DisableArmReq"}
        for op in ("start", "home", "stop"):
            recipe = self.lifecycle[op]
            if not recipe:
                if require_complete:
                    raise ValueError(f"Commissioning incomplete: lifecycle.{op}")
                continue
            if not isinstance(recipe, list):
                raise ValueError(f"Lifecycle recipe lifecycle.{op} must be a list")
            variants: list[str] = []
            for cmd in recipe:
                if not isinstance(cmd, dict) or cmd.get("method") != "execute_manipulation":
                    raise ValueError(f"Invalid lifecycle command in lifecycle.{op}")
                params = cmd.get("params", {})
                if not isinstance(params, dict) or len(params) != 1:
                    raise ValueError(f"Invalid lifecycle command params in lifecycle.{op}")
                variant = next(iter(params))
                if variant not in allowed_variants:
                    raise ValueError(f"Unsupported lifecycle variant {variant!r} in lifecycle.{op}")
                variants.append(variant)
            if op in ("start", "home") and "PresetWholeBodyMoveReq" not in variants:
                raise ValueError(f"Home preset missing in lifecycle.{op}")
            if op == "stop" and (
                variants[-1] != "DisableArmReq" or "PresetWholeBodyMoveReq" not in variants[:-1]
            ):
                raise ValueError("Stop lifecycle must fold before releasing controller ownership")

    def validate_for_commissioned_motion(self, *, require_lifecycle: bool = True) -> None:
        """Fail fast when motion execution requires complete hardware commissioning."""
        for key in ("geometry_verified", "gripper_mapping_verified", "camera_mapping_verified"):
            if not getattr(self.commissioning, key):
                raise ValueError(f"Commissioning incomplete: {key}")
        if self.motion.workspace_base_m is None:
            raise ValueError("Commissioning incomplete: workspace_base_m")
        if require_lifecycle:
            self._validate_lifecycle_recipes(require_complete=True)

    @property
    def direct_host(self) -> str:
        """Direct IP/hostname of the robot head controller."""
        return self.ssh.hostname

    def load_kinematic_chain_data(self) -> dict[str, Any]:
        if self.calibrations.kinematic_chain_path is None:
            raise ValueError(f"Profile {self.profile_id!r} has no kinematic_chain_path configured")
        data = json.loads(self.calibrations.kinematic_chain_path.read_text(encoding="utf-8"))
        if data.get("model_name") != self.model_name:
            raise ValueError(
                f"Kinematic chain model mismatch: expected {self.model_name!r}, got {data.get('model_name')!r}"
            )
        if data.get("expected_model_digest") != self.expected_model_digest:
            raise ValueError("Kinematic chain model digest does not match RobotProfile.expected_model_digest")
        return data

    def load_camera_calibration(self) -> dict[str, Any]:
        if self.calibrations.camera_calibration_path is None:
            raise ValueError(f"Profile {self.profile_id!r} has no camera_calibration_path configured")
        data = json.loads(self.calibrations.camera_calibration_path.read_text(encoding="utf-8"))
        if data.get("machine_id") != self.machine_id:
            raise ValueError(
                f"Camera calibration belongs to {data.get('machine_id')!r}, expected {self.machine_id!r}"
            )
        return data

    def load_depth_calibration(self) -> dict[str, Any]:
        if self.calibrations.depth_calibration_path is None:
            raise ValueError(f"Profile {self.profile_id!r} has no depth_calibration_path configured")
        data = json.loads(self.calibrations.depth_calibration_path.read_text(encoding="utf-8"))
        if data.get("machine_id") != self.machine_id:
            raise ValueError(
                f"Depth calibration belongs to {data.get('machine_id')!r}, expected {self.machine_id!r}"
            )
        return data


def resolve_configs_root(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the ``configs/`` root directory via env override or repository layout."""
    environ = os.environ if env is None else env
    override = environ.get(ENV_CONFIG_DIR)
    if override:
        root = Path(override).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"{ENV_CONFIG_DIR} does not point to an existing directory: {root}")
        return root
    # src/x1_core/profile.py -> repo_root/configs
    repo_configs = Path(__file__).resolve().parents[2] / "configs"
    if repo_configs.is_dir():
        return repo_configs
    cwd_configs = Path.cwd().resolve() / "configs"
    if cwd_configs.is_dir():
        return cwd_configs
    raise ValueError("Cannot locate configs/ directory; set X1_CONFIG_DIR or pass an explicit JSON path")


def resolve_ksystem_schema_path(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the tracked ``configs/schemas/ksystem_protocol_schema.json`` file path."""
    path = (resolve_configs_root(env) / "schemas" / "ksystem_protocol_schema.json").resolve()
    if not path.is_file():
        raise ValueError(f"Tracked KSystem protocol schema not found: {path}")
    return path


def load_ksystem_schema(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Load the full KSystem Manipulation v1 JSON Schema from ``configs/schemas/``."""
    path = resolve_ksystem_schema_path(env=env)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "methods" not in data:
        raise ValueError(f"Invalid KSystem protocol schema document: {path}")
    return data


def resolve_profile_path(
    profile_id_or_path: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve a profile ID (e.g. ``x1_311_v3``) or JSON path to an existing file."""
    environ = os.environ if env is None else env
    target = profile_id_or_path if profile_id_or_path is not None else environ.get(ENV_ROBOT)
    if target is None or (isinstance(target, str) and not target.strip()):
        raise ValueError(
            f"No robot profile specified; pass profile_id_or_path (--robot/--config) or set {ENV_ROBOT}"
        )
    candidate = Path(target).expanduser()
    if candidate.suffix == ".json" or "/" in str(target) or "\\" in str(target) or candidate.is_file():
        resolved = candidate.resolve()
        if not resolved.is_file():
            raise ValueError(f"Robot profile file not found: {resolved}")
        return resolved
    profile_name = str(target).strip()
    configs_root = resolve_configs_root(environ)
    resolved = (configs_root / "robots" / f"{profile_name}.json").resolve()
    if not resolved.is_file():
        raise ValueError(f"Unknown robot profile {profile_name!r} (looked for {resolved})")
    return resolved


def _resolve_optional_asset(base_dir: Path, raw_path: Any, field_name: str) -> Path | None:
    if raw_path is None:
        return None
    rel = _require_non_empty_str(raw_path, field_name)
    p = Path(rel).expanduser()
    return (p if p.is_absolute() else (base_dir / p)).resolve()


def profile_from_dict(
    data: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
    source_path: Path | None = None,
    ssh_host: str | None = None,
    ssh_socket: str | None = None,
    env: Mapping[str, str] | None = None,
) -> RobotProfile:
    """Parse and validate a ``RobotProfile`` from a structured dictionary."""
    if not isinstance(data, Mapping):
        raise ValueError("Robot profile root must be a JSON object")
    environ = os.environ if env is None else env
    asset_root = (base_dir or (source_path.parent if source_path is not None else Path.cwd())).resolve()

    raw_ssh = data.get("ssh")
    if not isinstance(raw_ssh, Mapping):
        raise ValueError("Missing 'ssh' object in robot profile")
    effective_host = (
        ssh_host
        if ssh_host is not None
        else environ.get(ENV_SSH_HOST, raw_ssh.get("host"))
    )
    if ssh_socket is not None:
        effective_socket: str | None = ssh_socket or None
    elif ENV_SSH_SOCKET in environ:
        effective_socket = environ[ENV_SSH_SOCKET] or None
    else:
        raw_sock = raw_ssh.get("socket")
        effective_socket = _require_non_empty_str(raw_sock, "ssh.socket") if raw_sock else None

    ssh = SSHSettings(
        host=effective_host,
        socket=effective_socket,
        handcam_jump_host=raw_ssh.get("handcam_jump_host", "handcam"),
        connect_timeout_s=raw_ssh.get("connect_timeout_s", 8),
        server_alive_interval_s=raw_ssh.get("server_alive_interval_s", 10),
        server_alive_count_max=raw_ssh.get("server_alive_count_max", 2),
    )

    raw_ctrl = data.get("controller")
    if not isinstance(raw_ctrl, Mapping):
        raise ValueError("Missing 'controller' object in robot profile")
    controller = ControllerSettings(
        loopback_host=raw_ctrl.get("loopback_host", "127.0.0.1"),
        manipulation_port=raw_ctrl.get("manipulation_port"),
        manipulation_ws_path=raw_ctrl.get("manipulation_ws_path"),
        token_path=raw_ctrl.get("token_path"),
        app_port=raw_ctrl.get("app_port"),
        app_ws_path=raw_ctrl.get("app_ws_path", "/"),
        app_runtime_config_path=raw_ctrl.get("app_runtime_config_path"),
        camera_python_path=raw_ctrl.get("camera_python_path", "/usr/app/python"),
    )

    raw_cams = data.get("cameras")
    if not isinstance(raw_cams, Mapping):
        raise ValueError("Missing 'cameras' object in robot profile")
    raw_pairs = raw_cams.get("pairs")
    if not isinstance(raw_pairs, Mapping):
        raise ValueError("Missing 'cameras.pairs' object in robot profile")
    pairs_copy = {
        str(board): {str(k): v for k, v in mapping.items()}
        for board, mapping in raw_pairs.items()
        if isinstance(mapping, Mapping)
    }
    cameras = CameraSettings(
        pairs=pairs_copy,
        transport_width=raw_cams.get("transport_width", 640),
        transport_fps=raw_cams.get("transport_fps", 5.5),
        sync_max_delta_ns=raw_cams.get("sync_max_delta_ns", 2_000_000),
        warmup_frames=raw_cams.get("warmup_frames", 15),
        capture_max_age_s=raw_cams.get("capture_max_age_s", 0.5),
        state_max_age_s=raw_cams.get("state_max_age_s", 1.0),
        camera_max_age_s=raw_cams.get("camera_max_age_s", 1.0),
        max_observation_skew_s=raw_cams.get("max_observation_skew_s", 0.5),
    )

    raw_cal = data.get("calibrations", {})
    if not isinstance(raw_cal, Mapping):
        raise ValueError("'calibrations' must be an object")
    calibrations = CalibrationPaths(
        kinematic_chain_path=_resolve_optional_asset(
            asset_root, raw_cal.get("kinematic_chain_path"), "calibrations.kinematic_chain_path"
        ),
        camera_calibration_path=_resolve_optional_asset(
            asset_root, raw_cal.get("camera_calibration_path"), "calibrations.camera_calibration_path"
        ),
        depth_calibration_path=_resolve_optional_asset(
            asset_root, raw_cal.get("depth_calibration_path"), "calibrations.depth_calibration_path"
        ),
    )

    raw_table = data.get("table")
    if not isinstance(raw_table, Mapping):
        raise ValueError("Missing 'table' object in robot profile")
    origin_xyz = _require_finite_tuple(raw_table.get("origin_in_base_xyz"), 3, "table.origin_in_base_xyz")
    base_r_table = _validate_rotation_matrix_tuple(raw_table.get("base_r_table"), "table.base_r_table")
    table = TableSettings(
        table_z_m=raw_table.get("table_z_m"),
        origin_in_base_xyz=(origin_xyz[0], origin_xyz[1], origin_xyz[2]),
        base_r_table=base_r_table,
    )

    raw_arms = data.get("arms")
    if not isinstance(raw_arms, Mapping) or set(raw_arms) != {"left", "right"}:
        raise ValueError("'arms' must define 'left' and 'right'")
    arms: dict[str, ArmConfig] = {}
    for side, default_id in (("left", 0), ("right", 1)):
        arm_entry = raw_arms[side]
        if not isinstance(arm_entry, Mapping):
            raise ValueError(f"arms.{side} must be an object")
        grasp_raw = arm_entry.get("ee_to_grasp")
        grasp_spec = (
            RigidTransformSpec.from_raw(grasp_raw, f"arms.{side}.ee_to_grasp")
            if grasp_raw is not None
            else None
        )
        arms[side] = ArmConfig(
            arm_id=arm_entry.get("arm_id", default_id),
            flange_frame=arm_entry.get("flange_frame"),
            ee_frame=arm_entry.get("ee_frame"),
            base_in_native_xyzw=_validate_pose7_tuple(
                arm_entry.get("base_in_native_xyzw"), f"arms.{side}.base_in_native_xyzw"
            ),
            flange_to_ee_xyzw=_validate_pose7_tuple(
                arm_entry.get("flange_to_ee_xyzw"), f"arms.{side}.flange_to_ee_xyzw"
            ),
            ee_to_grasp=grasp_spec,
        )

    raw_grippers = data.get("grippers")
    if not isinstance(raw_grippers, Mapping):
        raise ValueError("Missing 'grippers' object in robot profile")
    grippers: dict[str, GripperConfig] = {}
    for side, default_id in (("left", 0), ("right", 1)):
        g_entry = raw_grippers.get(side)
        if not isinstance(g_entry, Mapping):
            raise ValueError(f"grippers.{side} must be an object")
        nv = g_entry.get("native_values")
        op = g_entry.get("openings")
        if not isinstance(nv, Sequence) or not isinstance(op, Sequence):
            raise ValueError(f"grippers.{side} must define native_values and openings arrays")
        grippers[side] = GripperConfig(
            arm_id=g_entry.get("arm_id", default_id),
            native_values=_require_finite_tuple(nv, len(nv), f"grippers.{side}.native_values"),
            openings=_require_finite_tuple(op, len(op), f"grippers.{side}.openings"),
            unit=g_entry.get("unit"),
            default_timeout_s=g_entry.get("default_timeout_s", 3.0),
            max_current=g_entry.get("max_current"),
        )
    raw_policy = raw_grippers.get("command_policy", {})
    if not isinstance(raw_policy, Mapping):
        raise ValueError("grippers.command_policy must be an object")
    gripper_policy = GripperCommandPolicy(
        mode=raw_policy.get("mode", "continuous"),
        open_threshold=raw_policy.get("open_threshold", 0.9),
    )

    raw_motion = data.get("motion")
    if not isinstance(raw_motion, Mapping):
        raise ValueError("Missing 'motion' object in robot profile")
    ws_raw = raw_motion.get("workspace_base_m")
    ws_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None
    if ws_raw is not None:
        if not isinstance(ws_raw, (list, tuple)) or len(ws_raw) != 3:
            raise ValueError("motion.workspace_base_m must be null or 3 [min, max] intervals")
        parsed_axes = [
            _require_finite_tuple(axis_pair, 2, f"motion.workspace_base_m[{idx}]")
            for idx, axis_pair in enumerate(ws_raw)
        ]
        ws_bounds = (
            (parsed_axes[0][0], parsed_axes[0][1]),
            (parsed_axes[1][0], parsed_axes[1][1]),
            (parsed_axes[2][0], parsed_axes[2][1]),
        )
    motion = MotionLimits(
        control_hz=raw_motion.get("control_hz"),
        max_rows=raw_motion.get("max_rows"),
        linear_velocity_mps=raw_motion.get("linear_velocity_mps"),
        angular_velocity_rad_s=raw_motion.get("angular_velocity_rad_s"),
        max_row_translation_m=raw_motion.get("max_row_translation_m"),
        max_row_rotation_rad=raw_motion.get("max_row_rotation_rad"),
        max_block_translation_m=raw_motion.get("max_block_translation_m"),
        max_block_rotation_rad=raw_motion.get("max_block_rotation_rad"),
        max_step_translation_m=raw_motion.get("max_step_translation_m"),
        max_step_rotation_rad=raw_motion.get("max_step_rotation_rad"),
        workspace_base_m=ws_bounds,
    )

    raw_comm = data.get("commissioning")
    if not isinstance(raw_comm, Mapping):
        raise ValueError("Missing 'commissioning' object in robot profile")
    commissioning = CommissioningStatus(
        geometry_verified=raw_comm.get("geometry_verified"),
        gripper_mapping_verified=raw_comm.get("gripper_mapping_verified"),
        camera_mapping_verified=raw_comm.get("camera_mapping_verified"),
    )

    raw_lifecycle = data.get("lifecycle", {"start": None, "home": None, "stop": None})
    if not isinstance(raw_lifecycle, Mapping):
        raise ValueError("'lifecycle' must be an object")

    return RobotProfile(
        profile_id=data.get("profile_id"),
        machine_id=data.get("machine_id"),
        model_name=data.get("model_name"),
        expected_model_digest=data.get("expected_model_digest"),
        model_urdf_sha256=data.get("model_urdf_sha256"),
        motor_count=data.get("motor_count", 21),
        ssh=ssh,
        controller=controller,
        cameras=cameras,
        calibrations=calibrations,
        table=table,
        arms=arms,
        grippers=grippers,
        gripper_command_policy=gripper_policy,
        motion=motion,
        commissioning=commissioning,
        lifecycle={
            "start": raw_lifecycle.get("start"),
            "home": raw_lifecycle.get("home"),
            "stop": raw_lifecycle.get("stop"),
        },
        source_path=source_path,
    )


def load_profile(
    profile_id_or_path: str | Path | None = None,
    *,
    ssh_host: str | None = None,
    ssh_socket: str | None = None,
    env: Mapping[str, str] | None = None,
) -> RobotProfile:
    """Load and validate a ``RobotProfile`` from ``configs/robots/`` or an explicit JSON path."""
    path = resolve_profile_path(profile_id_or_path, env=env)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in robot profile {path}: {exc}") from exc
    profile = profile_from_dict(
        raw,
        base_dir=path.parent,
        source_path=path,
        ssh_host=ssh_host,
        ssh_socket=ssh_socket,
        env=env,
    )
    return replace(profile, source_path=path)
