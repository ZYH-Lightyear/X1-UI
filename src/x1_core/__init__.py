"""X1 Core: unified protocol, zero-install SSH transport, robot profiles, and kinematics."""

from __future__ import annotations

from x1_core.profile import (
    ArmConfig,
    CalibrationPaths,
    CameraSettings,
    CommissioningStatus,
    ControllerSettings,
    GripperCommandPolicy,
    GripperConfig,
    MotionLimits,
    RigidTransformSpec,
    RobotProfile,
    SSHSettings,
    TableSettings,
    load_profile,
    profile_from_dict,
    resolve_configs_root,
    resolve_profile_path,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ArmConfig",
    "CalibrationPaths",
    "CameraSettings",
    "CommissioningStatus",
    "ControllerSettings",
    "GripperCommandPolicy",
    "GripperConfig",
    "MotionLimits",
    "RigidTransformSpec",
    "RobotProfile",
    "SSHSettings",
    "TableSettings",
    "load_profile",
    "profile_from_dict",
    "resolve_configs_root",
    "resolve_profile_path",
]
