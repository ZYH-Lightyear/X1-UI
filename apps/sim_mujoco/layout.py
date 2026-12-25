"""Optional per-episode scene variants expressed in the fixed X1 base frame."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any


NEAR_RIGHT: dict[str, Any] = {
    "table_shift_x": -0.07,
    "blocks_xy": {"red": [0.21, -0.23], "blue": [0.21, -0.12]},
}
LAYOUTS: dict[str, dict[str, Any]] = {"near-right": NEAR_RIGHT}


def read_layout(folder: str | Path) -> dict[str, Any] | None:
    path = Path(folder) / "layout.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_model(xml: str | Path, layout: Mapping[str, Any] | None = None) -> Any:
    import mujoco as mj

    if not layout:
        return mj.MjModel.from_xml_path(str(xml))
    spec = mj.MjSpec.from_file(str(xml))
    for geom in spec.worldbody.geoms:
        if geom.type == mj.mjtGeom.mjGEOM_BOX:
            geom.pos[0] += layout["table_shift_x"]
    for name, xy in layout["blocks_xy"].items():
        spec.body(name).pos[:2] = xy
    return spec.compile()
