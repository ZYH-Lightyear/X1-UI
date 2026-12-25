"""KSystem plans. MuJoCo replays the arm references and simulates the grippers and objects."""

import io
import os
import json
import cv2
import subprocess
from types import SimpleNamespace as NS

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R

from layout import load_model
from scene import HERE, SRC, XML, FLIP, BLOCKS, build, CAL, DEPTH, camera_options
from cameras import cameras, base_arm, head_pose
from planning import capture, recorded_dispatch, request_for
from x1_codec import head_image
from frames import grasp_goal
from x1_codec import ARMS, read_arm


class X1Sim:
    def __init__(self, start_action=None, layout=None):
        self.template = capture(start_action or 151)
        home = self.template["snapshot"]
        self.dispatch_base = (
            recorded_dispatch(start_action)[0] if start_action is not None else None
        )
        self.first = True
        self.start_action = start_action
        self.packet = None
        self.m = load_model(XML if XML.exists() else build(), layout)
        self.camera_options = camera_options(self.m)
        self.d = mj.MjData(self.m)
        self.renderers = {}
        self.seq = 0
        self.fixed = {}
        self.arm_idx = {}
        self.history = []
        self.frames = []
        for p, values in zip(
            "blr", [home["body"]["position"], *[a["position"] for a in home["arms"]]]
        ):
            ids = [self.m.joint(f"{p}_joint{i + 1}").id for i in range(len(values))]
            self.fixed.update(zip(ids, values))
            self.arm_idx[p] = ids
        self.ids = list(self.fixed)
        self.qidx = self.m.jnt_qposadr[self.ids]
        self.vidx = self.m.jnt_dofadr[self.ids]
        self.d.qpos[self.qidx] = list(self.fixed.values())
        for arm, opening in zip(ARMS, home["gripper_opening_percent"]):
            self.d.actuator(arm[0]).ctrl[0] = -1.45 * opening / 100.0
        for j in SRC.findall("joint"):
            name = j.get("name")
            if "_claw_" in name and j.get("type") != "fixed":
                mimic = j.find("mimic")
                self.d.joint(name).qpos[0] = self.d.actuator(name[0]).ctrl[0] * (
                    1 if mimic is None else float(mimic.get("multiplier"))
                )
        # Settle free objects without letting soft gripper limits bias the initial reading.
        jaw_ids = [i for i in range(self.m.njnt) if "_claw_" in self.m.joint(i).name]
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

    def close(self):
        for r in self.renderers.values():
            r.close()

    def _step(self, vel):
        if round(self.d.time / self.m.opt.timestep) % 25 == 0 and len(
            self.frames
        ) <= round(self.d.time * 20):
            self.frames.append(self.d.qpos.copy())
        q = self.d.qpos[self.qidx].copy()
        self.d.qvel[self.vidx] = vel
        mj.mj_step(self.m, self.d)
        self.d.qpos[self.qidx] = q + vel * self.m.opt.timestep
        self.d.qvel[self.vidx] = 0

    def advance(self, duration):
        zero = np.zeros(len(self.ids))
        for _ in range(round(duration / self.m.opt.timestep)):
            self._step(zero)
        mj.mj_forward(self.m, self.d)

    def render(self, name, depth=False):
        if depth:
            name = "head_depth"
            w, h = DEPTH["size_wh"]
        elif name in CAL["intrinsics"]:
            w, h = CAL["source_wh"]
        else:
            w, h = (1280, 800) if name == "overview" else (640, 360)
        key = (w, h)
        if key not in self.renderers:
            # A multisampled depth resolve can select an off-centre sample (EGL).
            # Depth uses a single pixel-centre ray. Keep RGB antialiasing intact.
            samples = self.m.vis.quality.offsamples
            try:
                if depth:
                    self.m.vis.quality.offsamples = 0
                self.renderers[key] = mj.Renderer(self.m, height=h, width=w)
            finally:
                self.m.vis.quality.offsamples = samples
        r = self.renderers[key]
        if depth:
            r.enable_depth_rendering()
        else:
            r.disable_depth_rendering()
        r.update_scene(self.d, camera=name, scene_option=self.camera_options.get(name))
        return r.render().copy()

    def refresh(self):
        self.seq += 1
        self.sync_state()
        # Re-evaluate calibrated head axes at the actual simulated torso and neck state.
        q = self.obs["joints"]
        local = np.linalg.inv(base_arm(q)) @ head_pose(q)
        for sensor in ("head", "head_depth"):
            idx = self.m.camera(sensor).id
            self.m.cam_pos[idx] = local[:3, 3]
            self.m.cam_quat[idx] = np.roll(
                R.from_matrix(local[:3, :3] @ FLIP).as_quat(), 1
            )
        mj.mj_forward(self.m, self.d)
        self.raw = {name: self.render(name) for name in CAL["intrinsics"]}
        z = self.render("head", True)
        _, jpg = cv2.imencode(".jpg", cv2.cvtColor(self.raw["head"], cv2.COLOR_RGB2BGR))
        # Independent optical-Z raster, same exposure and intrinsics as the head packet.
        valid = (
            np.isfinite(z)
            & (z > 0)
            & (z < self.m.vis.map.zfar * self.m.stat.extent * 0.999)
        )
        self.depth = dict(
            jpg=jpg,
            mm=np.where(valid, np.rint(z * 1000), 0).astype(np.uint16),
            intrinsics=np.asarray(DEPTH["intrinsics"]),
            stamp=self.seq,
        )
        self.images = {"head": head_image(self.depth)}
        for side in ("left_wrist", "right_wrist"):
            bgr = cv2.cvtColor(self.raw[side], cv2.COLOR_RGB2BGR)
            frame = cv2.resize(bgr, (448, 252), interpolation=cv2.INTER_AREA)
            _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            self.images[side] = Image.open(io.BytesIO(jpg.tobytes())).convert("RGB")
        self.cams = cameras(self.images, self.obs, self.depth)

    def sync_state(self):
        contacts = {k: set() for k in BLOCKS}
        for c in self.d.contact:
            a, b = [self.m.geom(i).name for i in c.geom]
            if a in contacts:
                contacts[a].add(b)
            if b in contacts:
                contacts[b].add(a)
        self.contacts = contacts
        joints = []
        arms = {}
        for arm in ARMS:
            p = arm[0]
            ee = self.d.body(p + "_ee_frame")
            xyzq = [*ee.xpos, *R.from_matrix(ee.xmat.reshape(3, 3)).as_quat()]
            opening = float(
                np.clip(self.d.joint(p + "_claw_r_joint").qpos[0] / -1.45, 0, 1)
            )
            pads = {p + "_claw_" + side + "_link21" for side in "lr"}
            held = any(pads <= s for s in contacts.values())
            arms[arm] = dict(base_T_ee_xyz_m_xyzw=xyzq, opening=opening, grasped=held)
            joints.extend(
                self.d.qpos[self.m.jnt_qposadr[self.arm_idx[p]]].tolist()
                + [opening * 100]
            )
        self.obs = dict(
            arms=arms,
            joints=joints + self.d.qpos[self.m.jnt_qposadr[self.arm_idx["b"]]].tolist(),
            sequence=self.seq,
        )

    def state(self):
        return NS(
            **{
                arm: read_arm(a["base_T_ee_xyz_m_xyzw"], a["opening"], a["grasped"])
                for arm, a in self.obs["arms"].items()
            }
        )

    def gripper(self, arm, opening):
        self.first = False
        self.d.actuator(arm[0]).ctrl[0] = -1.45 * opening
        self.advance(0.65)
        self.sync_state()
        a = self.obs["arms"][arm]
        return NS(
            ok=True,
            executed=True,
            reached=abs(a["opening"] - opening) < 0.02,
            holding=a["grasped"],
        )

    def request(self, arm, xyz, pitch, yaw, roll, grip):
        return self.request_pose(arm, grasp_goal(xyz, pitch, yaw, roll), grip)

    def request_pose(self, arm, goal, grip):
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
        )
        return req

    def goto(self, arm, xyz, *, pitch, yaw, roll, grip=None):
        return self.move_pose(arm, grasp_goal(xyz, pitch, yaw, roll), grip)

    def move_pose(self, arm, goal, grip=None):
        xyz = goal[:3, 3]
        req = self.request_pose(arm, goal, grip)
        proc = subprocess.run(
            [
                str(
                    HERE
                    / ("arm_plan.sh" if os.getenv("X1_SIM_QEMU") == "1" else "plan.sh")
                )
            ],
            input=json.dumps(req),
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout)
        self.history.append((req, out))
        self.first = False
        if "q" not in out:
            return NS(ok=False, reached=False, executed=False, report=out["report"])
        traj = np.asarray(out["q"]).reshape(-1, 7)
        indices = [self.ids.index(i) for i in self.arm_idx[arm[0]]]
        assert out["dt"] == self.m.opt.timestep and np.allclose(
            traj[0], self.d.qpos[self.qidx[indices]]
        )
        vel = np.zeros(len(self.ids))
        if grip is not None:
            self.d.actuator(arm[0]).ctrl[0] = -1.45 * grip
        for diff in np.diff(traj, axis=0):
            vel[indices] = diff / out["dt"]
            self._step(vel)
        self.advance(0.14)
        self.sync_state()
        a = getattr(self.state(), arm)
        offset = float(np.linalg.norm(np.array(a.at) - xyz) * 1000)
        return NS(
            ok=True,
            executed=True,
            reached=True,
            err_mm=offset,
            samples=len(traj),
            report=out["report"],
        )
