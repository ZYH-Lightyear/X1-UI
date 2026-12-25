"""X1 Core: unified protocol, zero-install SSH transport, robot profiles, and kinematics.

Uses PEP 562 lazy module attribute resolution so importing pure-stdlib subpackages
like ``x1_core.protocol`` never eagerly imports third-party scientific libraries.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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
        load_ksystem_schema,
        load_profile,
        profile_from_dict,
        resolve_configs_root,
        resolve_ksystem_schema_path,
        resolve_profile_path,
    )
    from x1_core.remote.channels import (
        ControlChannel,
        DirectControlPair,
        StateFeed,
        StateSnapshot,
        read_credentials_over_ssh,
    )

__version__ = "0.1.0"

_PROFILE_EXPORTS = frozenset(
    {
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
        "load_ksystem_schema",
        "load_profile",
        "profile_from_dict",
        "resolve_configs_root",
        "resolve_ksystem_schema_path",
        "resolve_profile_path",
    }
)

_CHANNEL_EXPORTS = frozenset(
    {
        "ControlChannel",
        "DirectControlPair",
        "StateFeed",
        "StateSnapshot",
        "read_credentials_over_ssh",
    }
)

__all__ = [
    "__version__",
    *sorted(_PROFILE_EXPORTS),
    *sorted(_CHANNEL_EXPORTS),
]


def __getattr__(name: str) -> Any:
    if name in _PROFILE_EXPORTS:
        mod = importlib.import_module("x1_core.profile")
        return getattr(mod, name)
    if name in _CHANNEL_EXPORTS:
        mod = importlib.import_module("x1_core.remote.channels")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals().keys(), *__all__])
