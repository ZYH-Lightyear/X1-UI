"""X1 RoboAPI dual-arm Robot Client, task execution, recording, and single-arm plugin."""

from __future__ import annotations

from typing import Any

__all__ = [
    "Backend",
    "NotReady",
    "ObservationUnavailable",
    "TaskBackend",
    "make_server",
    "resolve_default_runtime_dir",
]


def __getattr__(name: str) -> Any:
    if name in {"Backend", "NotReady", "ObservationUnavailable", "resolve_default_runtime_dir"}:
        from methods.roboapi import backend

        return getattr(backend, name)
    if name == "make_server":
        from methods.roboapi.server import make_server

        return make_server
    if name == "TaskBackend":
        from methods.roboapi.task_execution import TaskBackend

        return TaskBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
