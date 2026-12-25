"""Offline visual URDF mesh simplifier for Control Hub's Three.js viewer.

Resolves the KSystem Host URDF package via ``ServiceConfig.ksystem_host_source``
and ``RobotProfile.model_name`` with zero hardcoded checkout paths or model names.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from x1_core.profile import ENV_ROBOT, RobotProfile, load_profile
from x1_core.services import ServiceConfig, load_services_config


HERE = Path(__file__).resolve().parent


def _vec(node: ET.Element | None, key: str) -> list[float]:
    if node is None:
        return [0.0, 0.0, 0.0]
    raw = node.get(key, "0 0 0")
    return [float(x) for x in raw.split()]


def build_web_model(
    *,
    profile: RobotProfile | None = None,
    services: ServiceConfig | None = None,
    urdf_model_dir: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    import fast_simplification

    resolved_profile = (
        profile
        if profile is not None
        else load_profile(os.environ.get(ENV_ROBOT, "x1_311_v3"))
    )
    resolved_services = services if services is not None else load_services_config()
    model_dir = (
        urdf_model_dir
        if urdf_model_dir is not None
        else (resolved_services.ksystem_host_source / "robot_models" / resolved_profile.model_name)
    )
    dest_dir = output_dir if output_dir is not None else (HERE / "static")
    dest_dir.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(model_dir / "urdf" / "robot.urdf")
    meshes: dict[str, list[int]] = {}
    links: dict[str, str] = {}
    binary = bytearray()

    for link in tree.findall("link"):
        visual = link.find("visual")
        if visual is None:
            continue
        origin = visual.find("origin")
        if any(_vec(origin, "xyz") + _vec(origin, "rpy")):
            raise ValueError(f"Non-zero visual origin unsupported for link {link.get('name')!r}")
        mesh_el = visual.find("geometry/mesh")
        if mesh_el is None or not mesh_el.get("filename"):
            continue
        mesh_name = Path(mesh_el.get("filename", "")).name
        link_name = link.get("name")
        if link_name:
            links[link_name] = mesh_name
        if mesh_name in meshes:
            continue
        data = (model_dir / "meshes" / mesh_name).read_bytes()
        count = struct.unpack_from("<I", data, 80)[0]
        tris = np.ndarray(
            (count, 3, 3), dtype="<f4", buffer=data, offset=96, strides=(50, 12, 4)
        )
        vertices, idx = np.unique(
            tris.reshape(-1, 3).round(6), axis=0, return_inverse=True
        )
        target_tris = 3600 if not mesh_name.startswith("claw") else 1100
        points, faces = fast_simplification.simplify(
            vertices.astype("float64"),
            idx.reshape(-1, 3).astype("int32"),
            target_count=min(target_tris, count - 1),
        )
        meshes[mesh_name] = [len(binary), len(points), int(faces.size)]
        binary.extend(points.astype("<f4").tobytes())
        binary.extend(faces.astype("<u2").tobytes())
        binary.extend(bytes((-len(binary)) % 4))

    joints: list[dict[str, Any]] = []
    for j in tree.findall("joint"):
        axis_el = j.find("axis")
        parent_el = j.find("parent")
        child_el = j.find("child")
        joints.append(
            {
                "name": j.get("name"),
                "parent": parent_el.get("link") if parent_el is not None else None,
                "child": child_el.get("link") if child_el is not None else None,
                "xyz": _vec(j.find("origin"), "xyz"),
                "rpy": _vec(j.find("origin"), "rpy"),
                "axis": (
                    _vec(axis_el, "xyz")
                    if axis_el is not None and j.get("type") != "fixed"
                    else None
                ),
            }
        )

    (dest_dir / "model.bin").write_bytes(binary)
    manifest = {"meshes": meshes, "links": links, "joints": joints}
    (dest_dir / "model.json").write_text(json.dumps(manifest), encoding="utf-8")
    return {"bytes": len(binary), "links": len(links), "joints": len(joints)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot",
        default=os.environ.get(ENV_ROBOT, "x1_311_v3"),
        help="Robot profile ID or JSON path",
    )
    parser.add_argument("--urdf-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=HERE / "static")
    args = parser.parse_args()
    stats = build_web_model(
        profile=load_profile(args.robot),
        urdf_model_dir=args.urdf_dir,
        output_dir=args.output_dir,
    )
    print(stats["bytes"], stats["links"], stats["joints"])


if __name__ == "__main__":
    main()
