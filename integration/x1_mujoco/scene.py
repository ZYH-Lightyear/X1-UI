"""Build a fixed-base HB200s v3 MJCF from the Host URDF and X1 camera calibration."""

import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from xml.etree.ElementTree import SubElement as add

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = HERE / "build"
URDF = (
    ROOT / "work/official/ksystem-host/robot_models/HB200s_v3_26w42_3d/urdf/robot.urdf"
)
OFFLINE = ROOT / "work/diagnostics/rua-red-blue-225227/offline"
TEMPLATE = json.loads((OFFLINE / "req/151.json").read_text())
HOME = TEMPLATE["snapshot"]
DEPTH = json.loads((HERE / "depth311.json").read_text())
BODY = HOME["body"]["position"]
sys.path.insert(0, str(HERE.parent / "x1_riemann"))
from cameras import CAL, base_arm, head_pose, transform  # noqa: E402

BLOCKS = {"red": (0.24, 0.13, 0.781), "blue": (0.24, 0.25, 0.781)}
SRC = ET.parse(URDF).getroot()
FLIP = np.diag([1, -1, -1])
XML = BUILD / "scene.xml"


def camera_options(model):
    """Hide the lens housing only in the two registered head passes."""
    import mujoco as mj

    # Group 1 remains visible with MuJoCo's default options. Assign after
    # loading so previously generated scene files use the same visibility.
    model.geom("b_link1").group[0] = 1
    head = mj.MjvOption()
    head.geomgroup[1] = 0
    return {"head": head, "head_depth": head}


def vec(a):
    return " ".join(map(str, a))


def pose(p, rot):
    return dict(pos=vec(p), quat=vec(np.roll(rot.as_quat(), 1)))


def origin(node):
    o = node.find("origin")
    if o is None:
        return {}
    return pose(
        o.get("xyz", "0 0 0").split(),
        R.from_euler("xyz", np.fromstring(o.get("rpy", "0 0 0"), sep=" ")),
    )


def mesh_file(src):
    import trimesh

    dest = BUILD / (src.stem + ".stl")
    if not dest.exists() or dest.stat().st_mtime < src.stat().st_mtime:
        mesh = trimesh.load_mesh(src)
        if len(mesh.faces) > 18000:
            mesh = mesh.simplify_quadric_decimation(face_count=18000)
        mesh.export(dest)
    return dest.name


def camera(body, name, T):
    if name == "head_depth":
        w, h = DEPTH["size_wh"]
        fx, fy, cx, cy = DEPTH["intrinsics"]
    else:
        w, h = CAL["source_wh"]
        k = CAL["intrinsics"][name]
        fx, fy, cx, cy = (k[key] for key in ("fx", "fy", "cx", "cy"))
    # MuJoCo specifies the offset of the image centre from the optical axis.
    add(
        body,
        "camera",
        name=name,
        resolution=vec([w, h]),
        sensorsize=vec([w * 0.001, h * 0.001]),
        focalpixel=vec([fx, fy]),
        principalpixel=vec([(w - 1) / 2 - cx, (h - 1) / 2 - cy]),
        **pose(T[:3, 3], R.from_matrix(T[:3, :3] @ FLIP)),
    )


def build():
    BUILD.mkdir(exist_ok=True)
    root = ET.Element("mujoco", model="X1 tabletop")
    add(
        root,
        "compiler",
        angle="radian",
        inertiafromgeom="auto",
        boundmass="0.001",
        boundinertia="0.00001",
    )
    add(
        root,
        "option",
        timestep=".002",
        integrator="implicitfast",
        cone="elliptic",
        impratio="10",
    )
    visual = add(root, "visual")
    add(visual, "global", offwidth="1280", offheight="800")
    add(visual, "map", znear=".002", zfar="5")
    add(
        visual,
        "headlight",
        ambient=".43 .43 .43",
        diffuse=".45 .45 .45",
        specular=".1 .1 .1",
    )
    asset = add(root, "asset")
    add(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".20 .27 .34",
        rgb2=".28 .35 .41",
        width="512",
        height="512",
    )
    world = add(root, "worldbody")
    eq = add(root, "equality")
    act = add(root, "actuator")
    add(
        world,
        "light",
        pos="1 -1 3.5",
        dir="-.25 .35 -1",
        diffuse=".36 .36 .35",
        cutoff="55",
    )
    add(
        world,
        "geom",
        type="plane",
        size="0 0 .1",
        rgba=".27 .33 .4 1",
        contype="2",
        conaffinity="4",
    )
    add(
        world,
        "geom",
        name="table",
        type="box",
        pos=".65 0 .74",
        size=".5 1 .02",
        rgba=".83 .795 .72 1",
        contype="2",
        conaffinity="5",
    )
    for x in [0.21, 1.09]:
        for y in [-0.94, 0.94]:
            add(
                world,
                "geom",
                type="box",
                pos=vec([x, y, 0.36]),
                size=".03 .03 .36",
                rgba=".23 .27 .32 1",
                contype="2",
                conaffinity="5",
            )
    for name, xyz in BLOCKS.items():
        obj = add(world, "body", name=name, pos=vec(xyz))
        add(obj, "freejoint")
        add(
            obj,
            "geom",
            type="box",
            name=name,
            size=".02 .02 .02",
            mass=".04",
            contype="4",
            conaffinity="7",
            rgba=(".87 .052 .045 1" if name == "red" else ".028 .28 .87 1"),
            friction="1 .003 .0001",
            solref=".005 1",
        )
    eye = np.array([-0.94, -3.23, 1.82])
    z = eye - [0.39, 0, 0.675]
    x = np.cross([0, 0, 1], z)
    add(
        world,
        "camera",
        name="overview",
        pos=vec(eye),
        xyaxes=vec([*x, *np.cross(z, x)]),
        fovy="35",
    )
    eye = np.array([0.77, 0.60, 1.18])
    z = eye - [0.24, 0.19, 0.863]
    x = np.cross([0, 0, 1], z)
    add(
        world,
        "camera",
        name="detail",
        pos=vec(eye),
        xyaxes=vec([*x, *np.cross(z, x)]),
        fovy="32",
    )
    loaded = set()

    def link(parent, name, j=None):
        body = add(
            parent,
            "body",
            name=name,
            gravcomp="1",
            **(origin(j) if j is not None else {}),
        )
        if j is not None and j.get("type") != "fixed":
            n = j.get("name")
            lim = j.find("limit")
            jaw = "_claw_" in n
            add(
                body,
                "joint",
                name=n,
                axis=j.find("axis").get("xyz"),
                range=lim.get("lower") + " " + lim.get("upper"),
                armature="0.0002" if jaw else "100",
                damping=".012" if jaw else "0",
            )
            mimic = j.find("mimic")
            if mimic is not None:
                add(
                    eq,
                    "joint",
                    joint1=n,
                    joint2=mimic.get("joint"),
                    polycoef="0 " + mimic.get("multiplier") + " 0 0 0",
                    solref=".004 1",
                )
            elif jaw:
                add(
                    act,
                    "position",
                    name=n[0],
                    joint=n,
                    kp="3",
                    kv=".13",
                    ctrlrange="-1.45 0",
                )
        for v in SRC.findall(f"link[@name='{name}']/visual"):
            file = URDF.parent / v.find("geometry/mesh").get("filename")
            if file.stem not in loaded:
                add(
                    asset, "mesh", name=file.stem, file=mesh_file(file), inertia="shell"
                )
                loaded.add(file.stem)
            dark = "claw" in name or name in (
                "b_link1",
                "b_link3",
                "l_link6",
                "r_link6",
            )
            color = ".15 .19 .24 1" if dark else ".8 .86 .93 1"
            add(
                body,
                "geom",
                name=name,
                type="mesh",
                mesh=file.stem,
                rgba=color,
                contype="1",
                conaffinity="6",
                density="360",
                friction="1.4 .003 .0001",
                solref=".005 1",
                **origin(v),
            )
        if name == "arm_base_link":
            q = [0] * 16 + BODY
            for sensor in ("head", "head_depth"):
                camera(body, sensor, np.linalg.inv(base_arm(q)) @ head_pose(q))
        if name in ("l_ee_frame", "r_ee_frame"):
            arm = "left" if name[0] == "l" else "right"
            e = CAL["extrinsics"][arm + "_hand"]
            camera(body, arm + "_wrist", transform(e["rotation"], e["shift"]))
        for joint in SRC.findall("joint"):
            if joint.find("parent").get("link") == name:
                link(body, joint.find("child").get("link"), joint)

    link(world, "base_link")
    ET.indent(root)
    ET.ElementTree(root).write(XML)
    return XML


if __name__ == "__main__":
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(build()))
    print(XML, m.njnt, m.ncam)
