"""Policy Lab web archive and static evaluation viewer package."""

from __future__ import annotations

from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parents[1]
CATALOG_PATH = APP_DIR / "catalog.json"
SITE_DIR = APP_DIR / "site"

__all__ = ["APP_DIR", "CATALOG_PATH", "REPO_ROOT", "SITE_DIR"]
