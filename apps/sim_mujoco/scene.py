"""Build a fixed-base X1 MJCF scene from the KSystem Host URDF and profile calibrations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET
from xml.etree.ElementTree import SubElement as add

import numpy as np
from scipy.spatial.transform import Rotation as R

from apps.sim_mujoco.paths import (
    SimPaths,
    depth_intrinsics_vector,
    resolve_sim_paths,
    resolve_sim_profile,
)
from x1_core.kinematics.transforms import (
    KinematicChain,
    arm_base_in_base,
    head_camera_in_base,
    make_transform,
)
from x1_core.profile import RobotProfile
from x1_core.services import ServiceConfig


BLOCKS: dict[str, tuple[float, float, float]] = {
    "red": (0.24, 0.13, 0.781),
    "blue": (0.24, 0.25, 0.781),
}
FLIP = np.diag([1.0, -1.0, -1.0])


def camera_options(model: Any) -> dict[str, Any]:
    """Hide the head lens housing geom only during the two registered head camera passes."""
    import mujoco as mj

    model.geom("b_link1").group[0] = 1
    head = mj.MjvOption()
    head.geomgroup[1] = 0
    return {"head": head, "head_depth": head}


def _vec(values: Any) -> str:
    return " ".join(str(x) for x in values)


def _pose(pos: Any, rot: R) -> dict[str, str]:
    return {"pos": _vec(pos), "quat": _vec(np.roll(rot.as_quat(), 1))}


def _origin(node: ET.Element | None) -> dict[str, str]:
    if node is None:
        return {}
    o = node.find("origin")
    if o is None:
        return {}
    return _pose(
        o.get("xyz", "0 0 0").split(),
        R.from_euler("xyz", np.fromstring(o.get("rpy", "0 0 0"), sep=" ")),
    )


def _mesh_file(src: Path, build_dir: Path) -> str:
    import trimesh

    dest = build_dir / f"{src.stem}.stl"
    if not dest.exists() or dest.stat().st_mtime < src.stat().st_mtime:
        mesh = trimesh.load_mesh(src)
        if len(mesh.faces) > 18000:
            mesh = mesh.simplify_quadric_decimation(face_count=18000)
        mesh.export(dest)
    return dest.name


def load_urdf_root(paths: SimPaths) -> ET.Element:
    return ET.parse(paths.urdf_path).getroot()


def build(
    *,
    profile: RobotProfile | None = None,
    services: ServiceConfig | None = None,
) -> Path:
    resolved_profile = resolve_sim_profile(profile)
    paths = resolve_sim_paths(profile=resolved_profile, services=services)
    paths.build_dir.mkdir(parents=True, exist_ok=True)

    chain = KinematicChain.from_profile(resolved_profile)
    cal = resolved_profile.load_camera_calibration()
    depth_cal = resolved_profile.load_depth_calibration()
    depth_intr = depth_intrinsics_vector(depth_cal)
    template = json.loads((paths.offline_dir / "req" / "151.json").read_text(encoding="utf-8"))
    body_home = template["snapshot"]["body"]["position"]
    src_root = load_urdf_root(paths)

    def add_camera(body_el: ET.Element, name: str, T: np.ndarray) -> None:
        if name == "head_depth":
            w, h = depth_cal["size_wh"]
            fx, fy, cx, cy = depth_intr
        else:
            w, h = cal["source_wh"]
            k = cal["intrinsics"][name]
            fx, fy, cx, cy = k["fx"], k["fy"], k["cx"], k["cy"]
        add(
            body_el,
            "camera",
            name=name,
            resolution=_vec([w, h]),
            sensorsize=_vec([w * 0.001, h * 0.001]),
            focalpixel=_vec([fx, fy]),
            principalpixel=_vec([(w - 1) / 2 - cx, (h - 1) / 2 - cy]),
            **_pose(T[:3, 3], R.from_matrix(T[:3, :3] @ FLIP)),
        )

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
    for x in (0.21, 1.09):
        for y in (-0.94, 0.94):
            add(
                world,
                "geom",
                type="box",
                pos=_vec([x, y, 0.36]),
                size=".03 .03 .36",
                rgba=".23 .27 .32 1",
                contype="2",
                conaffinity="5",
            )
    for name, xyz in BLOCKS.items():
        obj = add(world, "body", name=name, pos=_vec(xyz))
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
    z = eye - np.array([0.39, 0.0, 0.675])
    x_axis = np.cross([0, 0, 1], z)
    add(
        world,
        "camera",
        name="overview",
        pos=_vec(eye),
        xyaxes=_vec([*x_axis, *np.cross(z, x_axis)]),
        fovy="35",
    )
    eye = np.array([0.77, 0.60, 1.18])
    z = eye - np.array([0.24, 0.19, 0.863])
    x_axis = np.cross([0, 0, 1], z)
    add(
        world,
        "camera",
        name="detail",
        pos=_vec(eye),
        xyaxes=_vec([*x_axis, *np.cross(z, x_axis)]),
        fovy="32",
    )
    loaded: set[str] = set()

    def build_link(
        parent_el: ET.Element, name: str, joint_el: ET.Element | None = None
    ) -> None:
        body = add(
            parent_el,
            "body",
            name=name,
            gravcomp="1",
            **(_origin(joint_el) if joint_el is not None else {}),
        )
        if joint_el is not None and joint_el.get("type") != "fixed":
            jname = joint_el.get("name", "")
            lim = joint_el.find("limit")
            axis_el = joint_el.find("axis")
            jaw = "_claw_" in jname
            assert lim is not None and axis_el is not None
            add(
                body,
                "joint",
                name=jname,
                axis=axis_el.get("xyz", "0 0 1"),
                range=f"{lim.get('lower')} {lim.get('upper')}",
                armature="0.0002" if jaw else "100",
                damping=".012" if jaw else "0",
            )
            mimic = joint_el.find("mimic")
            if mimic is not None:
                add(
                    eq,
                    "joint",
                    joint1=jname,
                    joint2=mimic.get("joint", ""),
                    polycoef=f"0 {mimic.get('multiplier')} 0 0 0",
                    solref=".004 1",
                )
            elif jaw:
                add(
                    act,
                    "position",
                    name=jname[0],
                    joint=jname,
                    kp="3",
                    kv=".13",
                    ctrlrange="-1.45 0",
                )
        for v in src_root.findall(f"link[@name='{name}']/visual"):
            mesh_el = v.find("geometry/mesh")
            assert mesh_el is not None
            file = paths.urdf_path.parent / str(mesh_el.get("filename"))
            if file.stem not in loaded:
                add(
                    asset,
                    "mesh",
                    name=file.stem,
                    file=_mesh_file(file, paths.build_dir),
                    inertia="shell",
                )
                loaded.add(file.stem)
            dark = "claw" in name or name in ("b_link1", "b_link3", "l_link6", "r_link6")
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
                **_origin(v),
            )
        if name == chain.arm_base_frame:
            q = [0.0] * 16 + list(body_home)
            local_head = np.linalg.inv(arm_base_in_base(q, chain)) @ head_camera_in_base(
                q, chain, cal["extrinsics"]["head"]
            )
            for sensor in ("head", "head_depth"):
                add_camera(body, sensor, local_head)
        if name in (
            resolved_profile.arms["left"].ee_frame,
            resolved_profile.arms["right"].ee_frame,
        ):
            side = "left" if name == resolved_profile.arms["left"].ee_frame else "right"
            hand_ext = cal["extrinsics"][f"{side}_hand"]
            add_camera(
                body,
                f"{side}_wrist",
                make_transform(hand_ext["rotation"], hand_ext["shift"]),
            )
        for child_joint in src_root.findall("joint"):
            parent_link = child_joint.find("parent")
            child_link = child_joint.find("child")
            if parent_link is not None and parent_link.get("link") == name and child_link is not None:
                build_link(body, str(child_link.get("link")), child_joint)

    build_link(world, chain.root_frame)
    ET.indent(root)
    ET.ElementTree(root).write(paths.xml_path)
    return paths.xml_path


if __name__ == "__main__":
    import mujoco

    xml_out = build()
    model = mujoco.MjModel.from_xml_path(str(xml_out))
    print(xml_out, model.njnt, model.ncam)
