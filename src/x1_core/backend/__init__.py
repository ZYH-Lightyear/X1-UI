"""Shared X1 robot backend, Control Hub monitor client, letterbox observation export, and step RPC."""

from __future__ import annotations

from x1_core.backend.monitor import (
    DEFAULT_HEAD_RGB_SIZE_WH,
    MONITOR_CAMERA_SOURCES,
    MonitorClient,
    decode_head_rgb,
    observe_with_head_rgbd,
)
from x1_core.backend.observation import (
    DEFAULT_CANVAS_WH,
    export_letterbox_observation,
)
from x1_core.backend.robot import (
    OperatorStop,
    X1RobotBackend,
    camera_name,
    read_arm_state,
)
from x1_core.backend.rpc import dispatch_step_rpc

__all__ = [
    "DEFAULT_CANVAS_WH",
    "DEFAULT_HEAD_RGB_SIZE_WH",
    "MONITOR_CAMERA_SOURCES",
    "MonitorClient",
    "OperatorStop",
    "X1RobotBackend",
    "camera_name",
    "decode_head_rgb",
    "dispatch_step_rpc",
    "export_letterbox_observation",
    "observe_with_head_rgbd",
    "read_arm_state",
]
