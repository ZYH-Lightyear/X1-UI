"""Controlled loader for the external gitignored upstream Ora checkout."""

from __future__ import annotations

from collections.abc import Mapping
import importlib
from pathlib import Path
from typing import Any

from x1_core.profile import resolve_configs_root
from x1_core.services import (
    ENV_ORA_SOURCE,
    ServiceConfig,
    activate_third_party_source,
    load_services_config,
)


def resolve_ora_source_path(
    *,
    services: ServiceConfig | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the upstream Ora checkout path via ``ORA_SOURCE`` or ``configs/services.json``."""
    cfg = services if services is not None else load_services_config(env=env)
    return cfg.ora_source


def ensure_ora_importable(
    *,
    services: ServiceConfig | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Activate ``third_party/ora`` (or ``ORA_SOURCE``) and verify ``ora`` imports cleanly."""
    try:
        path = activate_third_party_source("ora", services=services, env=env)
    except FileNotFoundError as exc:
        raise ImportError(
            f"Upstream Ora package is not available: {exc}. "
            f"Link the upstream checkout at <repo>/third_party/ora or set {ENV_ORA_SOURCE}."
        ) from exc
    try:
        importlib.import_module("ora")
    except ImportError as exc:
        raise ImportError(
            f"Located upstream Ora directory at {path}, but importing 'ora' failed: {exc}"
        ) from exc
    return path


def load_ora_module(
    module_name: str,
    *,
    services: ServiceConfig | None = None,
    env: Mapping[str, str] | None = None,
) -> Any:
    """Import and return an upstream ``ora.*`` submodule via the controlled loader."""
    ensure_ora_importable(services=services, env=env)
    return importlib.import_module(module_name)


def resolve_ora_frames_path(
    filename: str = "ora_frames.json",
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve a promoted Ora frame calibration JSON file from ``configs/calibrations/``."""
    path = (resolve_configs_root(env) / "calibrations" / filename).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Ora frame calibration file not found: {path}")
    return path
