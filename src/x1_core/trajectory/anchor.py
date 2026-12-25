"""Ora lookahead trajectory timing helpers."""

from __future__ import annotations

from collections.abc import MutableMapping
import math
from typing import Any

from x1_core.profile import RobotProfile


def compute_lookahead_timings(
    rows: int,
    speed: float = 1.0,
    *,
    base_hz: float = 30.0,
    first_step_frames: int = 5,
    linear_mps: float | None = None,
    angular_rad_s: float | None = None,
) -> dict[str, Any]:
    """Compute Ora first-frame lookahead segment durations and scaled velocities.

    At 30 Hz and ``first_step_frames=5``, ``segment_durations_s`` equals
    ``[5 * dt] + [dt] * (rows - 1)`` where ``dt = 1 / (base_hz * speed)``.
    """
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise ValueError("rows must be a positive integer")
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(float(speed)):
        raise ValueError("playback speed must be finite")
    spd = float(speed)
    if not (0.25 <= spd <= 1.0):
        raise ValueError("playback speed must be between 0.25 and 1.0")
    if isinstance(base_hz, bool) or not isinstance(base_hz, (int, float)) or float(base_hz) <= 0.0:
        raise ValueError("base_hz must be positive")
    if isinstance(first_step_frames, bool) or not isinstance(first_step_frames, int) or first_step_frames < 1:
        raise ValueError("first_step_frames must be a positive integer")

    dt = 1.0 / (float(base_hz) * spd)
    out: dict[str, Any] = {
        "segment_durations_s": [first_step_frames * dt] + [dt] * (rows - 1),
    }
    if linear_mps is not None:
        out["linear_velocity_mps"] = float(linear_mps) * spd
    if angular_rad_s is not None:
        out["angular_velocity_rad_s"] = float(angular_rad_s) * spd
    return out


def apply_lookahead_timing(
    chunk: MutableMapping[str, Any],
    profile: RobotProfile,
    speed: float = 1.0,
    *,
    first_step_frames: int = 5,
) -> MutableMapping[str, Any]:
    """Apply Ora lookahead segment durations and velocity scaling to a trajectory chunk."""
    timings = compute_lookahead_timings(
        int(chunk["rows"]),
        speed,
        base_hz=profile.motion.control_hz,
        first_step_frames=first_step_frames,
        linear_mps=profile.motion.linear_velocity_mps,
        angular_rad_s=profile.motion.angular_velocity_rad_s,
    )
    req = chunk["native_request"]["DualFollowXquatTrajectoryReq"]
    req.update(timings)
    return chunk
