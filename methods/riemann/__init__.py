"""Riemann-RUA 27B X1 runtime adapter built on ``x1_core.backend`` and ``x1_core.services``."""

from __future__ import annotations

from typing import Any

__all__ = [
    "load_snapshot",
    "preview",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from methods.riemann import run_task

        return getattr(run_task, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
