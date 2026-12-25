"""Optional per-episode scene variants, expressed in the fixed X1 base frame."""

import json
import mujoco as mj

NEAR_RIGHT = {
    "table_shift_x": -0.07,
    "blocks_xy": {"red": [0.21, -0.23], "blue": [0.21, -0.12]},
}
LAYOUTS = {"near-right": NEAR_RIGHT}


def read_layout(folder):
    path = folder / "layout.json"
    return json.loads(path.read_text()) if path.exists() else None


def load_model(xml, layout=None):
    if not layout:
        return mj.MjModel.from_xml_path(str(xml))
    spec = mj.MjSpec.from_file(str(xml))
    # The table and four legs are the scene's static world boxes.
    for geom in spec.worldbody.geoms:
        if geom.type == mj.mjtGeom.mjGEOM_BOX:
            geom.pos[0] += layout["table_shift_x"]
    for name, xy in layout["blocks_xy"].items():
        spec.body(name).pos[:2] = xy
    return spec.compile()
