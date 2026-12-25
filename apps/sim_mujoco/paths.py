"""Path and calibration resolvers for ``apps.sim_mujoco`` via ``x1_core``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

from x1_core.profile import ENV_ROBOT, RobotProfile, load_profile
from x1_core.services import ServiceConfig, load_services_config


HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class SimPaths:
    package_dir: Path
    data_root: Path
    build_dir: Path
    runs_dir: Path
    reports_dir: Path
    offline_dir: Path
    archived_run_dir: Path
    xml_path: Path
    alignment_path: Path
    urdf_path: Path
    three_dir: Path
    web_dir: Path


def resolve_sim_profile(
    profile: RobotProfile | str | Path | None = None,
) -> RobotProfile:
    if isinstance(profile, RobotProfile):
        return profile
    target = profile if profile is not None else os.environ.get(ENV_ROBOT, "x1_311_v3")
    return load_profile(target)


def resolve_sim_paths(
    *,
    profile: RobotProfile | str | Path | None = None,
    services: ServiceConfig | None = None,
) -> SimPaths:
    resolved_profile = resolve_sim_profile(profile)
    resolved_services = services if services is not None else load_services_config()
    data_root = resolved_services.sim_mujoco_data_dir
    build_dir = data_root / "build"
    return SimPaths(
        package_dir=HERE,
        data_root=data_root,
        build_dir=build_dir,
        runs_dir=data_root / "runs",
        reports_dir=data_root / "reports",
        offline_dir=data_root / "offline",
        archived_run_dir=data_root / "archived_run",
        xml_path=build_dir / "scene.xml",
        alignment_path=build_dir / "alignment.json",
        urdf_path=(
            resolved_services.ksystem_host_source
            / "robot_models"
            / resolved_profile.model_name
            / "urdf"
            / "robot.urdf"
        ),
        three_dir=resolved_services.ksystem_host_source / "node_modules" / "three",
        web_dir=HERE / "web",
    )


def depth_intrinsics_vector(
    depth_calibration: Mapping[str, Any],
) -> tuple[float, float, float, float]:
    """Normalize depth calibration intrinsics (mapping or 4-vector) to ``(fx, fy, cx, cy)``."""
    raw = depth_calibration["intrinsics"]
    if isinstance(raw, Mapping):
        return (
            float(raw["fx"]),
            float(raw["fy"]),
            float(raw["cx"]),
            float(raw["cy"]),
        )
    return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
