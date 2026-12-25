#!/usr/bin/env python3
"""Offline 3D projection from a saved PEAR RGB-D capture. Does not connect to a robot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from x1_core.kinematics.cameras import pixel_to_3d
from x1_core.kinematics.transforms import make_transform


def project(folder: str | Path, u: int, v: int, base: bool = False) -> dict[str, Any]:
    """Back-project pixel ``(u, v)`` from ``depth.npy`` + ``meta.json`` via ``x1_core.kinematics``."""
    folder_path = Path(folder)
    meta = json.loads((folder_path / "meta.json").read_text(encoding="utf-8"))
    depth = np.load(folder_path / "depth.npy", allow_pickle=False)
    xyz = pixel_to_3d(depth, u, v, meta["intrinsics_depth"]).tolist()
    result: dict[str, Any] = {
        "depth_pixel": [u, v],
        "camera_optical_xyz_m": xyz,
        "axes": "X right, Y down, Z forward",
        "accuracy_validated": False,
    }
    if base:
        g = meta.get("geometry")
        if not g or not g.get("valid"):
            raise ValueError("No validated dynamic camera-to-base transform in this capture")
        c, d, r = meta["camera"], meta["depth"], meta["robot"]
        if (
            not r.get("valid")
            or r.get("stale")
            or r.get("sensor_stale")
            or c["source_timestamp_ns"] != d["source_timestamp_ns"]
            or c["calibration"]["head_angles"]["sample_timestamp_ns"] != r["source_timestamp_ns"]
        ):
            raise ValueError("Geometry/state sample association failed")
        rot = np.asarray(g["camera_to_base_rotation"], dtype=float).reshape(3, 3)
        trans = np.asarray(g["camera_to_base_translation"], dtype=float)
        cam_to_base = make_transform(rot, trans)
        result["base_link_xyz_m"] = pixel_to_3d(
            depth,
            u,
            v,
            meta["intrinsics_depth"],
            camera_to_base=cam_to_base,
        ).tolist()
        result["warning"] = (
            "Head only: deployed resize convention; external calibration and dynamic alignment "
            "not validated. Not an executable target."
        )
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("camera_dir")
    p.add_argument("u", type=int)
    p.add_argument("v", type=int)
    p.add_argument("--base", action="store_true")
    args = p.parse_args(argv)
    print(json.dumps(project(args.camera_dir, args.u, args.v, args.base), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
