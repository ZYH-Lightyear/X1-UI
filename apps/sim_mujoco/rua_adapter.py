"""MuJoCo simulator session adapter for the upstream RoboDojo harness runtime.

Built strictly on ``x1_core`` and upstream ``third_party/riemann-rua`` with zero
imports from ``methods/*`` or ``integration/*``.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
import io
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from PIL import Image

from apps.sim_mujoco.paths import resolve_sim_profile
from x1_core.kinematics.cameras import unpad_letterbox_pixels_to_grid
from x1_core.kinematics.transforms import (
    grasp_goal_to_arm_base_xquat,
    grasp_pose_in_table,
)
from x1_core.profile import RobotProfile
from x1_core.services import ServiceConfig, activate_third_party_source


def translate(
    op: str,
    args: Mapping[str, Any],
    *,
    profile: RobotProfile | None = None,
) -> dict[str, Any]:
    """Translate a RoboDojo step command into ``sim_worker`` JSON RPC arguments."""
    if op == "observe":
        return {"op": op, "seconds": 0.04 * int(args.get("steps", 1))}
    if op == "gripper":
        return {"op": op, "arm": args["arm"], "opening": args["opening"]}
    if op != "goto":
        raise ValueError(f"Unsupported simulator op: {op!r}")
    resolved_profile = resolve_sim_profile(profile)
    side = str(args["arm"])
    arm_cfg = resolved_profile.arms[side]
    if arm_cfg.ee_to_grasp is None:
        raise ValueError(f"Profile {resolved_profile.profile_id!r} arm {side!r} missing ee_to_grasp")
    goal = grasp_pose_in_table(args["xyz"], *args["angles"])
    xyz, quat = grasp_goal_to_arm_base_xquat(
        goal,
        base_T_table=resolved_profile.table.base_T_table(),
        base_T_arm_base=np.eye(4, dtype=float),
        ee_T_grasp=arm_cfg.ee_to_grasp.as_matrix(),
    )
    return {
        "op": "move",
        "arm": side,
        "base_T_ee": xyz + quat,
        "opening": args.get("grip"),
    }


def _load_upstream_runtime(services: ServiceConfig | None = None) -> dict[str, Any]:
    try:
        import riemann_rua  # noqa: F401
    except ImportError:
        activate_third_party_source(
            "riemann", "policy/Riemann-RUA/runtime/src", services=services
        )
    from riemann_rua.adapters.robodojo.clean.driver import (
        CLEAN_ROBODOJO,
        check_arm,
        parse_opening,
    )
    from riemann_rua.adapters.robodojo.clean.host import RobotHost, _num, point_of
    from riemann_rua.adapters.robodojo.clean.scene import Scene, View
    from riemann_rua.adapters.robodojo.clean.state import ArmReading, Snapshot
    from riemann_rua.adapters.robodojo.xpl.bridge import Bridge
    from riemann_rua.adapters.robodojo.xpl.session import RoboDojoSession
    from riemann_rua.core.runtime.kernel import CallFailed, Stop
    from riemann_rua.harness.prompts import PROMPTS
    from riemann_rua.robot import results as R
    from riemann_rua.robot.control.chain import slide
    from riemann_rua.robot.control.rig import GRASP_REACH
    from riemann_rua.robot.geometry import (
        angle_between,
        angles_of,
        display_angles,
        rotation_of,
    )
    from riemann_rua.robot.perception import spots
    from riemann_rua.robot.perception.cameras import Camera, check_cam
    from riemann_rua.robot.perception.rgb import hull
    from riemann_rua.robot.results import Spot

    return {
        "CLEAN_ROBODOJO": CLEAN_ROBODOJO,
        "check_arm": check_arm,
        "parse_opening": parse_opening,
        "RobotHost": RobotHost,
        "_num": _num,
        "point_of": point_of,
        "Scene": Scene,
        "View": View,
        "ArmReading": ArmReading,
        "Snapshot": Snapshot,
        "Bridge": Bridge,
        "RoboDojoSession": RoboDojoSession,
        "CallFailed": CallFailed,
        "Stop": Stop,
        "PROMPTS": PROMPTS,
        "R": R,
        "slide": slide,
        "GRASP_REACH": GRASP_REACH,
        "angle_between": angle_between,
        "angles_of": angles_of,
        "display_angles": display_angles,
        "rotation_of": rotation_of,
        "spots": spots,
        "Camera": Camera,
        "check_cam": check_cam,
        "hull": hull,
        "Spot": Spot,
    }


def build_sim_session(
    sim: Any,
    log: Callable[..., None],
    *,
    profile: RobotProfile | None = None,
    services: ServiceConfig | None = None,
) -> Any:
    """Instantiate a local ``SimSession`` backed by ``Simulator`` IPC."""
    rt = _load_upstream_runtime(services=services)
    resolved_profile = resolve_sim_profile(profile)
    table_z = float(resolved_profile.table.table_z_m or 0.760)
    rig = rt["CLEAN_ROBODOJO"].on_table(table_z)

    class _SimHeadDepth:
        def __init__(self, camera: Any, mm: np.ndarray, rect: Any) -> None:
            self.camera = camera
            self.mm = mm
            self.rect = rect

        def points(self, pixels: Any) -> np.ndarray:
            uv = np.asarray(pixels, dtype=float).reshape(-1, 2)
            ij, valid = unpad_letterbox_pixels_to_grid(uv, self.rect, self.mm.shape)
            x, y = ij[valid].T
            z = self.mm[y, x].astype(float) * 0.001
            good = np.isfinite(z) & (z > 0.0)
            rays = self.camera.rays(uv[valid][good])
            return (
                self.camera.position
                + rays * (z[good] / (rays @ self.camera.axis))[:, None]
            )

        def spot(self, pixel: Any) -> Any:
            hits = self.points([pixel])
            xyz = tuple(hits[0].tolist()) if len(hits) else None
            return rt["Spot"](
                xyz,
                "head",
                pixel,
                "registered X1 head RGB-D",
                warning=None
                if xyz
                else "No depth at this pixel (padding or missing sample)",
            )

    class _SimViews(rt["Scene"]):  # type: ignore[misc]
        def _pictures(self, snap: Any) -> dict[str, Any]:
            return {
                k: rt["View"](k, snap.seq, camera, snap.images[k], {})
                for k, camera in self.host.cameras_now().items()
            }

        def _measure(self, target: Any, allowed: Any, **kwargs: Any) -> Any:
            if (
                self.host.depth is not None
                and target.view.cam == "head"
                and target.given is None
            ):
                allowed = ["head"]
            return super()._measure(target, allowed, **kwargs)

        def _solve(
            self, sights: Any, height: Any, floor: Any, notes: Any
        ) -> Any:
            if (
                self.host.depth is not None
                and len(sights) == 1
                and sights[0].cam == "head"
            ):
                sight = sights[0]
                xyz = self.host.depth.points(np.argwhere(sight.mask)[:, ::-1])
                if len(xyz):
                    top = float(np.percentile(xyz[:, 2], 90))
                    if top > floor:
                        shape = rt["hull"].single(sight, floor, height=top - floor)
                        if shape.ok:
                            notes.append(
                                f"X1 head RGB-D: visible top p90, support assumed at z={floor:.3f}"
                            )
                            return shape, sights
                notes.append("RGB estimate: no usable head depth fit for this outline")
            return super()._solve(sights, height, floor, notes)

    class _SimHost(rt["RobotHost"]):  # type: ignore[misc]
        depth = None

        def cameras_now(self, cams: Any = None) -> Any:
            return self.sensors

        def _to_world(
            self, cam: Any, xy: Any, *, z: Any = None, pair: Any = None
        ) -> Any:
            cam = rt["check_cam"](cam)
            if np.ndim(xy) == 2:
                return [self._to_world(cam, row, z=z, pair=pair) for row in xy]
            camera = self.sensors[cam]
            pixel = rt["spots"].pixel_of(xy, camera)
            if z is not None and pair is not None:
                raise TypeError("give z= or pair=, not both")
            if z is not None:
                return rt["spots"].on_plane(
                    camera, pixel, float(z), f"plane z = {z}", table_z=self.rig.table_z
                )
            if pair is not None:
                return rt["spots"].from_pair(self.sensors, cam, pixel, pair)
            if cam == "head" and self.depth is not None:
                return self.depth.spot(pixel)
            return self.scene.surface_spot(cam, pixel)

        def _command(self, op: str, arm: str, **params: Any) -> dict[str, Any]:
            result = self.exchange(op, arm=arm, **params)
            if result["executed"] is False:
                raise rt["CallFailed"](
                    "NotExecuted",
                    "Command not executed. Check the current pose and revise the target.",
                )
            if not result["ok"] or (
                result["reached"] is False
                and not (
                    op == "gripper"
                    and params["opening"] == 0
                    and self.grasped[arm]
                )
            ):
                raise rt["CallFailed"](
                    "Blocked",
                    "Command did not finish at the target. Check state and look again.",
                )
            return result

        def _goto(
            self,
            arm: Any,
            xyz: Any = None,
            *,
            by: Any = None,
            pitch: Any = None,
            yaw: Any = None,
            roll: Any = None,
            grip: Any = None,
            path: str = "auto",
            dry_run: bool = False,
            contact: bool = False,
            gentle: bool = False,
        ) -> Any:
            arm = rt["check_arm"](arm)
            if dry_run or path not in ("auto", "line"):
                raise rt["CallFailed"](
                    "NotExecuted",
                    "X1 supports line or auto only. No IK preview is available.",
                )
            pose = self.driver.grasp_pose(arm)
            goal = pose[:3, 3].copy() if xyz is None else rt["point_of"](xyz)
            if by is not None:
                goal = goal + rt["point_of"](by)
            old = self.driver.asked[arm] or rt["angles_of"](pose[:3, :3])
            angles = tuple(
                a if b is None else rt["_num"](b, name)
                for a, b, name in zip(
                    old, (pitch, yaw, roll), ("pitch", "yaw", "roll")
                )
            )
            opening = None if grip is None else rt["parse_opening"](grip)
            result = self._command(
                "goto", arm, xyz=goal.tolist(), angles=angles, grip=opening
            )
            self.driver.asked[arm] = angles
            if opening is not None:
                self.driver.grip_goal[arm] = opening
            now = self.driver.grasp_pose(arm)
            return rt["R"].Move(
                arm,
                reached=result["reached"],
                moved=result["executed"],
                target=tuple(goal.tolist()),
                target_angles=angles,
                at=tuple(now[:3, 3].tolist()),
                angles=rt["display_angles"](now[:3, :3]),
                err_mm=float(1000.0 * np.linalg.norm(goal - now[:3, 3])),
                err_deg=math.degrees(
                    rt["angle_between"](now[:3, :3], rt["rotation_of"](*angles))
                ),
                steps=1,
                path="line",
            )

        def _gripper(self, arm: Any, opening: Any) -> Any:
            arm, goal = rt["check_arm"](arm), rt["parse_opening"](opening)
            self._command("gripper", arm, opening=goal)
            self.driver.grip_goal[arm] = goal
            return rt["R"].Grip(
                arm,
                opening=self.snap.arms[arm].gripper,
                width_m=math.nan,
                holding=self.grasped[arm],
                steps=1,
                goal=goal,
                notes=["X1 reports normalized opening only. Physical width unavailable."],
            )

        def _home(self, arm: str = "both") -> Any:
            offsets = {}
            targets = (
                self.rig.arms
                if arm in ("both", "all", None)
                else [rt["check_arm"](arm)]
            )
            for name in targets:
                start = self.driver.start_pose[name]
                p, y, r = rt["angles_of"](start[:3, :3])
                self._goto(name, start[:3, 3], pitch=p, yaw=y, roll=r)
                dist, turn = self.driver.home_offset(name)
                offsets[name] = (1000.0 * dist, turn)
            return rt["R"].Homing(arms=offsets, steps=len(offsets))

        def _wait(self, n: int = 1) -> Any:
            n = int(n)
            if not (1 <= n <= 200):
                raise rt["CallFailed"]("ValueError", "wait(n): n must be in 1..200")
            self.exchange("observe", steps=n)
            return rt["R"].Waited(steps=n, step_s=self.rig.step_s)

    class _SimSession(rt["RoboDojoSession"]):  # type: ignore[misc]
        host_type = _SimHost

        def __init__(self, folder: Path) -> None:
            super().__init__(rt["Bridge"](), {})
            self.folder = folder.resolve()

        def prompt_folder(self) -> str:
            return str(self.folder / "prompts")

        def timing_note(self) -> str:
            return (
                "MuJoCo X1. The torso is fixed. Each command refreshes images, depth and arm state. "
                "Use look to see the latest observation, wait to resample. Home and park return "
                "to episode start TCPs. Linear KSystem planning at half speed."
            )

        def open(self, settings: Any, rec: Any, attach: Any) -> None:
            self.rec = rec
            self.attach = attach
            dest = Path(self.prompt_folder())
            dest.mkdir(exist_ok=True)
            for base in (rt["PROMPTS"] / self.bench).glob("*.md"):
                if "." not in base.stem:
                    shutil.copyfile(base, dest / base.name)
            data = json.loads(
                (self.folder / "observation.json").read_text(encoding="utf-8")
            )
            pictures = {
                k: np.asarray(
                    Image.open(self.folder / f"{k}.png").convert("RGB")
                )
                for k in data["cameras"]
            }
            mm = (
                np.load(self.folder / "head_mm.npy", allow_pickle=False)
                if "head_depth" in data
                else None
            )
            self.install(data, pictures, mm, 0, 0)
            self.perception = True
            self.host.carry = None
            self.host.exchange = self.exchange
            self.host.driver.holding = lambda arm: self.host.grasped[arm]

        def install(
            self,
            data: Mapping[str, Any],
            pictures: dict[str, np.ndarray],
            mm: np.ndarray | None,
            seq: int,
            step_num: int,
        ) -> None:
            arms = {
                k: rt["ArmReading"](
                    np.asarray(v["joints"]),
                    rt["slide"](np.array(v["tcp"]), -rt["GRASP_REACH"]),
                    v["opening"],
                )
                for k, v in data["arms"].items()
            }
            snap = rt["Snapshot"](
                seq, arms, pictures, data["instruction"], step=step_num
            )
            if self.host is None:
                self.first = snap
                self.host = self.host_type(
                    self.bridge,
                    snap,
                    scene=_SimViews(log=self.rec.event),
                    log=self.rec.event,
                    attach=self.attach,
                    rig=rig,
                )
            else:
                self.host.snap = self.host.driver.now = snap
            self.host.grasped = {k: v["holding"] for k, v in data["arms"].items()}
            self.host.sensors = {
                k: rt["Camera"].from_cv(k, v["K"], v["T"], 640, 480)
                for k, v in data["cameras"].items()
            }
            self.host.depth = (
                _SimHeadDepth(
                    self.host.sensors["head"], mm, data["head_depth"]["rect"]
                )
                if mm is not None
                else None
            )
            self.rec.state(data["arms"])

        def card(self, settings: Any) -> tuple[str, dict[str, Any]]:
            text, used = super().card(settings)
            rgbd = self.host.depth is not None
            machine_id = resolved_profile.machine_id
            used["camera_calibration"] = (
                f"X1 {machine_id} RGB-D" if rgbd else f"X1 {machine_id} RGB"
            )
            if rgbd:
                text += (
                    "\nRegistered head depth is available. robot.to_world('head', (u, v)) "
                    "reads the visible surface directly. Use z= only for a known plane. "
                    "Head-mask measurements estimate top height from depth. Wrist views are RGB.\n"
                )
            else:
                text += "\nRGB-only snapshot. No registered depth is available.\n"
            used["table_z_m"] = self.host.rig.table_z
            return text, used

        def dispatch(self, name: str, args: Any, kwargs: Any) -> Any:
            return self.host.dispatch(name, args, kwargs)

        def exchange(self, op: str, **params: Any) -> dict[str, Any]:
            seq = self.host.snap.seq + 1
            if op != "observe":
                log(command={"id": seq, "op": op, **params})
            result = sim.call(
                **translate(op, params, profile=resolved_profile)
            )["result"]
            if op != "observe":
                log(action={"id": seq, **result})
            frame = sim.frame
            data = json.loads(
                (frame / "observation.json").read_text(encoding="utf-8")
            )
            images = {
                k: np.asarray(Image.open(frame / f"{k}.png").convert("RGB"))
                for k in data["cameras"]
            }
            mm = np.load(frame / "head_mm.npy", allow_pickle=False)
            self.host.driver.actions += params.get("steps", 1)
            self.install(data, images, mm, seq, self.host.driver.actions)
            return result

        def conclude(self, timeout_s: float) -> Any:
            self.bridge.conclude({})
            return self.bridge.verdict

    if hasattr(sim, "run"):
        return _SimSession(sim.run / "initial")

    # Stdin/stdout RPC mode used when spawned by ``run.py`` via ``remote_session.py``.
    class _StdioSimSession(_SimSession):
        def exchange(self, op: str, **params: Any) -> dict[str, Any]:
            seq = self.host.snap.seq + 1
            try:
                print(
                    json.dumps({"x1_rpc": {"id": seq, "op": op, **params}}),
                    file=sys.__stdout__,
                    flush=True,
                )
                msg = json.loads(sys.stdin.readline())
                if msg["id"] != seq:
                    raise ValueError("Mismatched acknowledgement")
                data = msg["obs"]

                def unpack(key: str) -> io.BytesIO:
                    return io.BytesIO(
                        base64.b64decode(msg["files"][key], validate=True)
                    )

                pictures = {
                    k: np.asarray(
                        Image.open(unpack(f"{k}.png")).convert("RGB")
                    )
                    for k in data["cameras"]
                }
                mm = np.load(unpack("head_mm.npy"), allow_pickle=False)
                self.host.driver.actions += params.get("steps", 1)
                self.install(data, pictures, mm, seq, self.host.driver.actions)
                return msg["feedback"]
            except Exception as exc:
                self.bridge.conclude({})
                raise rt["Stop"]("X1 session closed, no replay.") from exc

    return _StdioSimSession(Path(sim))
