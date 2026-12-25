"""KSystem planner-driven MuJoCo tabletop simulator for X1."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import io
import json
import os
import subprocess
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R

from apps.sim_mujoco.layout import load_model
from apps.sim_mujoco.paths import (
    depth_intrinsics_vector,
    resolve_sim_paths,
    resolve_sim_profile,
)
from apps.sim_mujoco.planning import capture, recorded_dispatch, request_for
from apps.sim_mujoco.scene import BLOCKS, FLIP, build, camera_options, load_urdf_root
from x1_core.backend.monitor import decode_head_rgb
from x1_core.backend.robot import read_arm_state
from x1_core.kinematics.cameras import CameraModel, build_observation_cameras
from x1_core.kinematics.grippers import ARM_NAMES
from x1_core.kinematics.transforms import (
    KinematicChain,
    arm_base_in_base,
    grasp_pose_in_table,
    head_camera_in_base,
)
from x1_core.profile import RobotProfile
from x1_core.services import ServiceConfig


def _encode_jpeg_rgb(rgb: np.ndarray, *, quality: int = 95) -> np.ndarray:
    try:
        import cv2

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        params = [cv2.IMWRITE_JPEG_QUALITY, quality] if quality != 95 else []
        _, buf = cv2.imencode(".jpg", bgr, params)
        return buf
    except ImportError:
        out = io.BytesIO()
        Image.fromarray(rgb).save(out, format="JPEG", quality=quality)
        return np.frombuffer(out.getvalue(), dtype=np.uint8)


def _resize_wrist_rgb(rgb: np.ndarray, size_wh: tuple[int, int] = (448, 252)) -> Image.Image:
    try:
        import cv2

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        frame = cv2.resize(bgr, size_wh, interpolation=cv2.INTER_AREA)
        _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with Image.open(io.BytesIO(jpg.tobytes())) as img:
            return img.convert("RGB")
    except ImportError:
        resized = Image.fromarray(rgb).resize(size_wh, Image.Resampling.BOX)
        out = io.BytesIO()
        resized.save(out, format="JPEG", quality=80)
        out.seek(0)
        with Image.open(out) as img:
            return img.convert("RGB")


class X1Sim:
    """Offline MuJoCo simulator replaying KSystem arm references with simulated jaws & contacts."""

    def __init__(
        self,
        start_action: int | None = None,
        layout: Mapping[str, Any] | None = None,
        *,
        profile: RobotProfile | None = None,
        services: ServiceConfig | None = None,
    ) -> None:
        import mujoco as mj

        self._mj = mj
        self.profile = resolve_sim_profile(profile)
        self.chain = KinematicChain.from_profile(self.profile)
        self.paths = resolve_sim_paths(profile=self.profile, services=services)
        self.camera_calibration = self.profile.load_camera_calibration()
        self.depth_calibration = self.profile.load_depth_calibration()
        self.depth_intrinsics = depth_intrinsics_vector(self.depth_calibration)
        self.world_from_base = self.profile.table.world_from_base()

        self.template = capture(
            start_action or 151, profile=self.profile, services=services
        )
        home = self.template["snapshot"]
        self.dispatch_base = (
            recorded_dispatch(start_action, profile=self.profile, services=services)[0]
            if start_action is not None
            else None
        )
        self.first = True
        self.start_action = start_action
        self.packet: dict[str, Any] | None = None

        xml_path = (
            self.paths.xml_path
            if self.paths.xml_path.exists()
            else build(profile=self.profile, services=services)
        )
        self.m = load_model(xml_path, layout)
        self.camera_options = camera_options(self.m)
        self.d = mj.MjData(self.m)
        self.renderers: dict[tuple[int, int], Any] = {}
        self.seq = 0
        self.fixed: dict[int, float] = {}
        self.arm_idx: dict[str, list[int]] = {}
        self.history: list[tuple[dict[str, Any], dict[str, Any]]] = []
        self.frames: list[np.ndarray] = []
        self.raw: dict[str, np.ndarray] = {}
        self.depth: dict[str, Any] = {}
        self.images: dict[str, Image.Image] = {}
        self.cams: dict[str, CameraModel] = {}
        self.contacts: dict[str, set[str]] = {}
        self.obs: dict[str, Any] = {}

        for prefix, values in zip(
            "blr",
            [home["body"]["position"], *[a["position"] for a in home["arms"]]],
        ):
            ids = [
                self.m.joint(f"{prefix}_joint{i + 1}").id for i in range(len(values))
            ]
            self.fixed.update(zip(ids, values))
            self.arm_idx[prefix] = ids
        self.ids = list(self.fixed)
        self.qidx = self.m.jnt_qposadr[self.ids]
        self.vidx = self.m.jnt_dofadr[self.ids]
        self.d.qpos[self.qidx] = list(self.fixed.values())
        for side, opening in zip(ARM_NAMES, home["gripper_opening_percent"]):
            self.d.actuator(side[0]).ctrl[0] = -1.45 * opening / 100.0

        src_root = load_urdf_root(self.paths)
        for j in src_root.findall("joint"):
            jname = j.get("name", "")
            if "_claw_" in jname and j.get("type") != "fixed":
                mimic = j.find("mimic")
                mult = 1.0 if mimic is None else float(mimic.get("multiplier", "1"))
                self.d.joint(jname).qpos[0] = (
                    self.d.actuator(jname[0]).ctrl[0] * mult
                )

        jaw_ids = [
            i for i in range(self.m.njnt) if "_claw_" in self.m.joint(i).name
        ]
        qjaw = self.m.jnt_qposadr[jaw_ids]
        initial_jaw = self.d.qpos[qjaw].copy()
        self.advance(0.25)
        self.d.qpos[qjaw] = initial_jaw
        self.d.qvel[self.m.jnt_dofadr[jaw_ids]] = 0.0
        self.frames.clear()
        self.d.time = 0.0
        mj.mj_forward(self.m, self.d)
        self.frames.append(self.d.qpos.copy())
        self.sync_state()

    def close(self) -> None:
        for renderer in self.renderers.values():
            renderer.close()

    def _step(self, vel: np.ndarray) -> None:
        if round(self.d.time / self.m.opt.timestep) % 25 == 0 and len(
            self.frames
        ) <= round(self.d.time * 20):
            self.frames.append(self.d.qpos.copy())
        q = self.d.qpos[self.qidx].copy()
        self.d.qvel[self.vidx] = vel
        self._mj.mj_step(self.m, self.d)
        self.d.qpos[self.qidx] = q + vel * self.m.opt.timestep
        self.d.qvel[self.vidx] = 0.0

    def advance(self, duration: float) -> None:
        zero = np.zeros(len(self.ids))
        for _ in range(round(duration / self.m.opt.timestep)):
            self._step(zero)
        self._mj.mj_forward(self.m, self.d)

    def render(self, name: str, depth: bool = False) -> np.ndarray:
        if depth:
            name = "head_depth"
            w, h = self.depth_calibration["size_wh"]
        elif name in self.camera_calibration["intrinsics"]:
            w, h = self.camera_calibration["source_wh"]
        else:
            w, h = (1280, 800) if name == "overview" else (640, 360)
        key = (int(w), int(h))
        if key not in self.renderers:
            samples = self.m.vis.quality.offsamples
            try:
                if depth:
                    self.m.vis.quality.offsamples = 0
                self.renderers[key] = self._mj.Renderer(
                    self.m, height=int(h), width=int(w)
                )
            finally:
                self.m.vis.quality.offsamples = samples
        renderer = self.renderers[key]
        if depth:
            renderer.enable_depth_rendering()
        else:
            renderer.disable_depth_rendering()
        renderer.update_scene(
            self.d, camera=name, scene_option=self.camera_options.get(name)
        )
        return renderer.render().copy()

    def refresh(self) -> None:
        self.seq += 1
        self.sync_state()
        q = self.obs["joints"]
        local = np.linalg.inv(arm_base_in_base(q, self.chain)) @ head_camera_in_base(
            q, self.chain, self.camera_calibration["extrinsics"]["head"]
        )
        for sensor in ("head", "head_depth"):
            idx = self.m.camera(sensor).id
            self.m.cam_pos[idx] = local[:3, 3]
            self.m.cam_quat[idx] = np.roll(
                R.from_matrix(local[:3, :3] @ FLIP).as_quat(), 1
            )
        self._mj.mj_forward(self.m, self.d)
        self.raw = {
            name: self.render(name)
            for name in self.camera_calibration["intrinsics"]
        }
        z = self.render("head", True)
        jpg = _encode_jpeg_rgb(self.raw["head"])
        valid = (
            np.isfinite(z)
            & (z > 0)
            & (z < self.m.vis.map.zfar * self.m.stat.extent * 0.999)
        )
        self.depth = {
            "jpg": jpg,
            "mm": np.where(valid, np.rint(z * 1000.0), 0).astype(np.uint16),
            "intrinsics": np.asarray(self.depth_intrinsics, dtype=float),
            "stamp": self.seq,
        }
        self.images = {"head": decode_head_rgb(self.depth)}
        for wrist in ("left_wrist", "right_wrist"):
            self.images[wrist] = _resize_wrist_rgb(self.raw[wrist])
        self.cams = build_observation_cameras(
            {k: img.size for k, img in self.images.items()},
            joints=self.obs["joints"],
            arm_ee_poses_in_base={
                side: self.obs["arms"][side]["base_T_ee_xyz_m_xyzw"]
                for side in ARM_NAMES
            },
            chain=self.chain,
            camera_calibration=self.camera_calibration,
            world_from_base=self.world_from_base,
            head_depth=self.depth,
        )

    def sync_state(self) -> None:
        contacts: dict[str, set[str]] = {k: set() for k in BLOCKS}
        for c in self.d.contact:
            a, b = [self.m.geom(i).name for i in c.geom]
            if a in contacts:
                contacts[a].add(b)
            if b in contacts:
                contacts[b].add(a)
        self.contacts = contacts
        joints: list[float] = []
        arms: dict[str, dict[str, Any]] = {}
        for side in ARM_NAMES:
            prefix = side[0]
            ee_body = self.d.body(self.profile.arms[side].ee_frame)
            xyzq = [
                *ee_body.xpos.tolist(),
                *R.from_matrix(ee_body.xmat.reshape(3, 3)).as_quat().tolist(),
            ]
            opening = float(
                np.clip(self.d.joint(f"{prefix}_claw_r_joint").qpos[0] / -1.45, 0.0, 1.0)
            )
            pads = {f"{prefix}_claw_{s}_link21" for s in "lr"}
            held = any(pads <= s for s in contacts.values())
            arms[side] = {
                "base_T_ee_xyz_m_xyzw": xyzq,
                "opening": opening,
                "grasped": held,
            }
            joints.extend(
                self.d.qpos[self.m.jnt_qposadr[self.arm_idx[prefix]]].tolist()
                + [opening * 100.0]
            )
        self.obs = {
            "arms": arms,
            "joints": joints
            + self.d.qpos[self.m.jnt_qposadr[self.arm_idx["b"]]].tolist(),
            "sequence": self.seq,
        }

    def state(self) -> SimpleNamespace:
        return SimpleNamespace(
            **{
                side: read_arm_state(
                    a["base_T_ee_xyz_m_xyzw"],
                    a["opening"],
                    a["grasped"],
                    profile=self.profile,
                    arm=side,
                )
                for side, a in self.obs["arms"].items()
            }
        )

    def gripper(self, arm: str, opening: float) -> SimpleNamespace:
        self.first = False
        self.d.actuator(arm[0]).ctrl[0] = -1.45 * float(opening)
        self.advance(0.65)
        self.sync_state()
        a = self.obs["arms"][arm]
        return SimpleNamespace(
            ok=True,
            executed=True,
            reached=abs(a["opening"] - float(opening)) < 0.02,
            holding=a["grasped"],
        )

    def request(
        self,
        arm: str,
        xyz: Sequence[float],
        pitch: float,
        yaw: float,
        roll: float,
        grip: float | None,
    ) -> dict[str, Any]:
        return self.request_pose(arm, grasp_pose_in_table(xyz, pitch, yaw, roll), grip)

    def request_pose(
        self, arm: str, goal: np.ndarray, grip: float | None
    ) -> dict[str, Any]:
        self.sync_state()
        req, self.packet = request_for(
            self.template,
            self.obs,
            arm,
            goal,
            grip,
            self.first,
            self.dispatch_base,
            self.seq + len(self.history) + 1,
            self.d.time,
            profile=self.profile,
            chain=self.chain,
        )
        return req

    def goto(
        self,
        arm: str,
        xyz: Sequence[float],
        *,
        pitch: float,
        yaw: float,
        roll: float,
        grip: float | None = None,
    ) -> SimpleNamespace:
        return self.move_pose(arm, grasp_pose_in_table(xyz, pitch, yaw, roll), grip)

    def move_pose(
        self, arm: str, goal: np.ndarray, grip: float | None = None
    ) -> SimpleNamespace:
        xyz = goal[:3, 3]
        req = self.request_pose(arm, goal, grip)
        plan_script = self.paths.package_dir / (
            "arm_plan.sh" if os.getenv("X1_SIM_QEMU") == "1" else "plan.sh"
        )
        plan_env = dict(os.environ, X1_SIM_DATA_DIR=str(self.paths.data_root))
        proc = subprocess.run(
            [str(plan_script)],
            input=json.dumps(req),
            stdout=subprocess.PIPE,
            env=plan_env,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout)
        self.history.append((req, out))
        self.first = False
        if "q" not in out:
            return SimpleNamespace(
                ok=False, reached=False, executed=False, report=out["report"]
            )
        traj = np.asarray(out["q"]).reshape(-1, 7)
        indices = [self.ids.index(i) for i in self.arm_idx[arm[0]]]
        assert out["dt"] == self.m.opt.timestep and np.allclose(
            traj[0], self.d.qpos[self.qidx[indices]]
        )
        vel = np.zeros(len(self.ids))
        if grip is not None:
            self.d.actuator(arm[0]).ctrl[0] = -1.45 * float(grip)
        for diff in np.diff(traj, axis=0):
            vel[indices] = diff / out["dt"]
            self._step(vel)
        self.advance(0.14)
        self.sync_state()
        arm_state = getattr(self.state(), arm)
        offset = float(np.linalg.norm(np.array(arm_state.at) - xyz) * 1000.0)
        return SimpleNamespace(
            ok=True,
            executed=True,
            reached=True,
            err_mm=offset,
            samples=len(traj),
            report=out["report"],
        )
