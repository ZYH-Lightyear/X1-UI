"""NativeRUA-9B-RoboDojo X1 adapter built on ``x1_core.backend`` and ``x1_core.services``."""

from __future__ import annotations

from typing import Any

__all__ = [
    "X1Backend",
    "arm_states",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from methods.nativerua import x1_backend

        return getattr(x1_backend, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
