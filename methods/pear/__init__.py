"""X1 PEAR-style snapshot observation, VLM action proposals, and gated KSystem execution."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ARM_KEYS",
    "PARTS",
    "capture",
    "load_config",
    "main",
    "model_proposal",
    "observation_ready",
    "parse_action",
    "plan",
    "project",
    "quat",
    "rpy",
    "state_for_model",
    "validate_action",
]


def __getattr__(name: str) -> Any:
    if name == "project":
        from methods.pear.pixel_to_3d import project

        return project
    if name in __all__:
        from methods.pear import cli

        return getattr(cli, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
