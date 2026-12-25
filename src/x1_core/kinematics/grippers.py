"""Piecewise-monotonic native <-> normalized gripper opening mapper, binary
close-biased command policy, and ``SetGripperReq`` builder.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from x1_core.kinematics.transforms import require_finite_array
from x1_core.profile import GripperCommandPolicy, GripperConfig


ARM_NAMES = ("left", "right")


def resolve_arm_id(arm: str | int) -> int:
    if isinstance(arm, bool):
        raise ValueError("Arm identifier must be 'left', 'right', 0, or 1")
    if isinstance(arm, int):
        if arm not in (0, 1):
            raise ValueError(f"Arm ID must be 0 or 1, got {arm}")
        return arm
    if arm in ARM_NAMES:
        return ARM_NAMES.index(arm)
    raise ValueError(f"Unknown arm identifier: {arm!r}")


class GripperMapper:
    """Piecewise-linear monotonic converter between KSystem native gripper units and [0, 1] opening."""

    def __init__(self, config: GripperConfig) -> None:
        self.config = config
        self.native = require_finite_array(config.native_values, (len(config.native_values),))
        self.opening = require_finite_array(config.openings, (len(config.openings),))
        if len(self.native) < 2 or not np.all(np.diff(self.native) > 0):
            raise ValueError("Native gripper knots must increase")
        diffs = np.diff(self.opening)
        if not (np.all(diffs > 0) or np.all(diffs < 0)) or set(
            (float(self.opening[0]), float(self.opening[-1]))
        ) != {0.0, 1.0}:
            raise ValueError("Opening knots must be strictly monotonic from 0 to 1 or 1 to 0")
        self._opening_order = np.argsort(self.opening)

    def observe(self, native_value: float) -> float:
        """Map measured native gripper feedback to normalized ``[0, 1]`` opening (clamping endpoint overshoot)."""
        x = float(native_value)
        if not np.isfinite(x):
            raise ValueError("Non-finite measured gripper value")
        return float(np.interp(x, self.native, self.opening))

    def target(self, opening_value: float) -> float:
        """Map normalized ``[0, 1]`` target opening to native KSystem gripper angle."""
        x = float(opening_value)
        if not np.isfinite(x) or not (0.0 <= x <= 1.0):
            raise ValueError("Gripper opening must be within [0,1]")
        return float(
            np.interp(
                x,
                self.opening[self._opening_order],
                self.native[self._opening_order],
            )
        )

    def switch_target(self, command_value: float, open_threshold: float = 0.9) -> float:
        """Map policy command through a binary close-biased threshold in ``(0, 1]``."""
        x = float(command_value)
        if not np.isfinite(x):
            raise ValueError("Non-finite gripper command")
        if not (0.0 < open_threshold <= 1.0):
            raise ValueError("Invalid gripper switch point")
        return self.target(1.0 if x >= open_threshold else 0.0)

    def command_to_native(
        self,
        command_value: float,
        policy: GripperCommandPolicy | None = None,
    ) -> float:
        """Convert normalized policy command using ``policy`` (continuous or binary_close_biased)."""
        if policy is not None and policy.mode == "binary_close_biased":
            return self.switch_target(command_value, policy.open_threshold)
        return self.target(command_value)


def normalize_opening_spec(opening: float | int | str) -> float:
    """Resolve ``'open'``, ``'close'``, or numeric ``0..1`` into a validated float in ``[0, 1]``."""
    if isinstance(opening, str):
        if opening == "open":
            return 1.0
        if opening == "close":
            return 0.0
        raise ValueError("Expected 'open', 'close', or 0..1")
    if isinstance(opening, bool) or not isinstance(opening, (int, float)):
        raise ValueError("Expected 'open', 'close', or 0..1")
    val = float(opening)
    if not np.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError("Expected open, close, or 0..1")
    return val


def build_gripper_request(
    arm: str | int,
    opening: float | int | str,
    *,
    mapper: GripperMapper | None = None,
    policy: GripperCommandPolicy | None = None,
    timeout_s: float = 3.0,
    max_current: float | None = None,
    delta_angle: float | None = None,
    check: bool = True,
) -> dict[str, Any]:
    """Build a schema-compliant KSystem ``SetGripperReq`` manipulation command."""
    arm_id = resolve_arm_id(arm)
    normalized = normalize_opening_spec(opening)
    if mapper is not None:
        native_angle = mapper.command_to_native(normalized, policy=policy)
    else:
        native_angle = 100.0 * normalized
    return {
        "SetGripperReq": {
            "arm_id": arm_id,
            "angle": float(native_angle),
            "delta_angle": delta_angle,
            "max_current": max_current,
            "timeout": float(timeout_s),
            "check": bool(check),
        }
    }
