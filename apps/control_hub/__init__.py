"""X1 Control Hub loopback web console, camera multiplexer, and WebM session recorder."""

from __future__ import annotations

from typing import Any

__all__ = [
    "CameraHub",
    "ControlHubHTTPServer",
    "ControlHubHandler",
    "ControlHubRobot",
    "Robot",
    "make_server",
    "preview_payload",
    "telemetry_from_robot_info",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from apps.control_hub import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
