#!/usr/bin/env python3
"""Backward-compatible CLI module alias re-exporting ``methods.pear.cli``."""

from __future__ import annotations

from methods.pear.cli import (
    ARM_KEYS,
    DEFAULT_ROBOT_PROFILE_ID,
    HERE,
    PARTS,
    capture,
    dump,
    extract,
    load_config,
    main,
    model_proposal,
    observation_ready,
    parse_action,
    plan,
    quat,
    remote,
    rpy,
    state_for_model,
    validate_action,
)

__all__ = [
    "ARM_KEYS",
    "DEFAULT_ROBOT_PROFILE_ID",
    "HERE",
    "PARTS",
    "capture",
    "dump",
    "extract",
    "load_config",
    "main",
    "model_proposal",
    "observation_ready",
    "parse_action",
    "plan",
    "quat",
    "remote",
    "rpy",
    "state_for_model",
    "validate_action",
]


if __name__ == "__main__":
    main()
