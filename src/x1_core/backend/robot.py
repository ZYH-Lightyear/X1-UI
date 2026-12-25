"""Shared X1 robot perception, kinematics, preview, and opt-in live execution backend."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from x1_core.backend.monitor import MonitorClient, observe_with_head_rgbd
from x1_core.kinematics.cameras import (
    CameraModel,
    Spot,
    build_observation_cameras,
    locate,
    project_resized_head_depth_pixel,
)
from x1_core.kinematics.grippers import (
    ARM_NAMES,
    GripperMapper,
    build_gripper_request,
    resolve_arm_id,
)
from x1_core.kinematics.requests import build_grasp_move_request
from x1_core.kinematics.transforms import (
    KinematicChain,
    arm_base_in_base,
    decode_grasp_pose,
    grasp_pose_in_table,
    pose_to_matrix,
)
from x1_core.profile import RobotProfile, load_profile
from x1_core.protocol.native import DispatchRejected
from x1_core.protocol.receipts import OperatorStop, check_operator_stop, did_execute
from x1_core.remote.channels import ControlChannel, DirectControlPair
from x1_core.remote.ssh import HeadRGBDCapture, capture_head_rgbd
from x1_core.services import ServiceConfig


def camera_name(name: str) -> str:
    """Normalize shorthand arm names ``('left', 'right')`` to ``'<arm>_wrist'``."""
    return f"{name}_wrist" if name in ARM_NAMES else name


def read_arm_state(
    ee_pose7_in_base: Sequence[float],
    opening: float,
    grasped: bool,
    *,
    profile: RobotProfile,
    arm: str = "left",
) -> SimpleNamespace:
    """Decode measured ``base_T_ee`` into world/table grasp TCP state namespace."""
    arm_cfg = profile.arms[arm]
    if arm_cfg.ee_to_grasp is None:
        raise ValueError(f"Profile {profile.profile_id!r} arm {arm!r} has no ee_to_grasp transform")
    reading = decode_grasp_pose(
        ee_pose7_in_base,
        world_from_base=profile.table.world_from_base(),
        ee_to_grasp=arm_cfg.ee_to_grasp.as_matrix(),
    )
    val = float(opening)
    return SimpleNamespace(
        at=reading.xyz,
        angles=reading.angles_deg,
        gripper=val,
        opening=val,
        holding=bool(grasped),
        width_m=None,
    )


class X1RobotBackend:
    """Profile-driven X1 perception & manipulation backend.

    Read-only / preview by default (``live=False``). Live execution opens a
    ``DirectControlPair`` reserving an isolated ``stop`` channel before ``action``.
    """

    def __init__(
        self,
        profile: RobotProfile | str | Path | None = None,
        *,
        live: bool = False,
        sample: tuple[Any, ...] | None = None,
        task: str = "",
        require_rgbd: bool = True,
        monitor_client: MonitorClient | None = None,
        services: ServiceConfig | None = None,
        control_pair_factory: Callable[[RobotProfile], DirectControlPair] = DirectControlPair,
        rgbd_capture_fn: Callable[[RobotProfile], HeadRGBDCapture | Mapping[str, Any]] = capture_head_rgbd,
        cancel_reason: str = "x1_backend_user_stop",
    ) -> None:
        if sample is not None and live:
            raise ValueError("Replay is read-only")
        self.profile = profile if isinstance(profile, RobotProfile) else load_profile(profile)
        self.chain = KinematicChain.from_profile(self.profile)
        self.camera_calibration = self.profile.load_camera_calibration()
        self.gripper_mappers = {
            side: GripperMapper(self.profile.grippers[side]) for side in ARM_NAMES
        }
        self.world_from_base = self.profile.table.world_from_base()
        self.base_T_table = self.profile.table.base_T_table()

        self.control_pair: DirectControlPair | None = None
        self.replay = sample is not None
        self.task = task
        self._require_rgbd = bool(require_rgbd)
        self._rgbd_capture_fn = rgbd_capture_fn
        self._cancel_reason = cancel_reason
        self.monitor_client = (
            monitor_client
            if monitor_client is not None
            else MonitorClient(services=services)
        )

        self.images: dict[str, Image.Image] = {}
        self.obs: dict[str, Any] = {}
        self.depth: dict[str, Any] | None = None
        self.camera_joints: tuple[float, ...] = ()
        self.cams: dict[str, CameraModel] = {}

        self.refresh(sample, rgbd=self._require_rgbd)
        self.start = self.state()

        if live:
            self.control_pair = control_pair_factory(self.profile)

    @property
    def channel(self) -> ControlChannel | None:
        return self.control_pair.action if self.control_pair is not None else None

    @property
    def cancel_channel(self) -> ControlChannel | None:
        return self.control_pair.stop if self.control_pair is not None else None

    def close(self) -> None:
        if self.control_pair is not None:
            self.control_pair.close()

    def __enter__(self) -> X1RobotBackend:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _build_cameras(self) -> dict[str, CameraModel]:
        return build_observation_cameras(
            {k: img.size for k, img in self.images.items()},
            joints=self.obs["joints"],
            arm_ee_poses_in_base={
                side: self.obs["arms"][side]["base_T_ee_xyz_m_xyzw"] for side in ARM_NAMES
            },
            chain=self.chain,
            camera_calibration=self.camera_calibration,
            world_from_base=self.world_from_base,
            head_depth=self.depth,
        )

    def _arm_joint_angles(self, arm: str, joints: Sequence[float]) -> list[float]:
        indices = (
            self.chain.left_arm_indices if arm == "left" else self.chain.right_arm_indices
        )
        return [float(joints[i]) for i in indices]

    def refresh(
        self,
        sample: tuple[Any, ...] | None = None,
        *,
        rgbd: bool | None = None,
    ) -> None:
        use_rgbd = self._require_rgbd if rgbd is None else bool(rgbd)
        if self.replay and sample is None:
            raise ValueError("Replay requires a saved sample")
        if self.control_pair is not None and sample is not None:
            raise ValueError("Cannot replace live observations with replay data")

        if sample is None:
            if use_rgbd:
                self.images, self.obs, self.depth = observe_with_head_rgbd(
                    self.profile,
                    self.monitor_client,
                    capture_fn=self._rgbd_capture_fn,
                )
            else:
                self.images, self.obs = self.monitor_client.observe(profile=self.profile)
                self.depth = None
        else:
            self.images, self.obs = sample[0], sample[1]
            self.depth = sample[2] if len(sample) >= 3 else None

        self.camera_joints = tuple(float(v) for v in self.obs["joints"])
        self.cams = self._build_cameras()

    def state(self) -> SimpleNamespace:
        return SimpleNamespace(
            **{
                side: read_arm_state(
                    arm_obs["base_T_ee_xyz_m_xyzw"],
                    arm_obs["opening"],
                    arm_obs["grasped"],
                    profile=self.profile,
                    arm=side,
                )
                for side, arm_obs in self.obs["arms"].items()
            }
        )

    def image(self, cam: str = "head") -> np.ndarray:
        return np.asarray(self.images[camera_name(cam)])

    def camera(self, cam: str = "head") -> CameraModel:
        return self.cams[camera_name(cam)]

    def look(
        self,
        cams: str | Sequence[str] = "head",
        *,
        marks: Sequence[Sequence[Any]] = (),
        crop: tuple[int, int, int, int] | None = None,
        zoom: float = 1,
        grid: bool = False,
        tile: bool = False,
    ) -> Image.Image | list[Image.Image]:
        if cams == "all":
            cams = list(self.images)
        if not isinstance(cams, str):
            pics = [
                self.look(c, marks=marks, crop=crop, zoom=zoom, grid=grid)  # type: ignore[misc]
                for c in cams
            ]
            if not tile:
                return pics  # type: ignore[return-value]
            joined = Image.new(
                "RGB",
                (sum(p.width for p in pics), max(p.height for p in pics)),  # type: ignore[union-attr]
            )
            pos = 0
            for p in pics:
                assert isinstance(p, Image.Image)
                joined.paste(p, (pos, 0))
                pos += p.width
            return joined

        im = self.images[camera_name(cams)].copy()
        draw = ImageDraw.Draw(im, "RGBA")
        if grid:
            x0, y0, x1, y1 = crop if crop is not None else (0, 0, *im.size)
            step = 20 if crop is not None else 40
            for x in range(x0 + (-x0) % step, x1, step):
                draw.line((x, y0, x, y1), fill=(20, 210, 255, 125))
                draw.text(
                    (x + 1, y0),
                    str(x),
                    fill="white",
                    stroke_width=1,
                    stroke_fill="black",
                )
            for y in range(y0 + (-y0) % step, y1, step):
                draw.line((x0, y, x1, y), fill=(255, 188, 20, 125))
                draw.text(
                    (x0, y + 1),
                    str(y),
                    fill="white",
                    stroke_width=1,
                    stroke_fill="black",
                )
        for mark in marks:
            x_raw, y_raw, *label = mark
            if x_raw == "world":
                pixel = self.to_pixel(y_raw, cams)
                if pixel is None:
                    continue
                px, py = pixel
            else:
                px, py = float(x_raw), float(y_raw)
            draw.ellipse((px - 5, py - 5, px + 5, py + 5), outline="lime", width=2)
            if label:
                draw.text((px + 6, py), str(label[0]), fill="lime")
        if crop is not None:
            im = im.crop(crop)
        if zoom != 1:
            return im.resize((round(im.width * zoom), round(im.height * zoom)))
        return im

    def find(self, cam: str, *, at: Sequence[float]) -> list[SimpleNamespace]:
        """Pixel-seeded contiguous RGB region via flood fill (no language segmentation)."""
        import cv2

        arr = self.image(cam)
        x, y = (round(float(v)) for v in at)
        mask = np.zeros((arr.shape[0] + 2, arr.shape[1] + 2), np.uint8)
        flags = cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | 4
        _, _, _, (u, v, w, h) = cv2.floodFill(
            arr.copy(), mask, (x, y), 0, (45,) * 3, (45,) * 3, flags
        )
        region = mask[1:-1, 1:-1].astype(bool)
        yy, xx = np.nonzero(region)
        return [
            SimpleNamespace(
                cam=cam,
                centroid=(float(xx.mean()), float(yy.mean())),
                box=(int(u), int(v), int(u + w), int(v + h)),
                mask=region,
                area=int(region.sum()),
            )
        ]

    def to_pixel(
        self, xyz: Sequence[float], cam: str = "head"
    ) -> tuple[float, float] | None:
        return self.camera(cam).project_in_bounds(xyz)

    def to_world(
        self,
        cam: str,
        xy: Sequence[float],
        *,
        z: float | None = None,
        pair: tuple[str | CameraModel, Sequence[float]] | None = None,
    ) -> Spot:
        """Back-project pixel ``xy`` to 3D table/world coordinates via depth, plane, or stereo."""
        if z is not None and pair is not None:
            raise ValueError("Use either z or pair")
        if z is not None:
            return locate(self.camera(cam), xy, z=float(z))
        if pair is not None:
            other_spec, other_xy = pair
            other_cam = (
                self.camera(other_spec)
                if isinstance(other_spec, str)
                else other_spec
            )
            return locate(self.camera(cam), xy, pair=(other_cam, other_xy))
        resolved_cam = camera_name(cam)
        if resolved_cam != "head":
            raise ValueError("Wrist views are RGB only. Use head pixels for depth.")
        if self.depth is None:
            raise ValueError("This snapshot has no head depth map")
        return project_resized_head_depth_pixel(
            self.depth["mm"],
            self.depth["intrinsics"],
            self.camera_joints,
            xy,
            self.images["head"].size,
            chain=self.chain,
            head_extrinsics=self.camera_calibration["extrinsics"]["head"],
            world_from_base=self.world_from_base,
        )

    def measure(
        self, target: Any, *, z: float | None = None
    ) -> SimpleNamespace:
        """Surface 3D point estimate for a ``find()`` region or ``(cam, xy)`` pair."""
        cam, xy = (
            (target.cam, target.centroid)
            if hasattr(target, "centroid")
            else target
        )
        spot = self.to_world(cam, xy, z=z)
        return SimpleNamespace(
            center=spot.xyz,
            source="head_depth" if z is None else "plane",
            pixel=xy,
            cam=cam,
        )

    def sync_state(self) -> dict[str, Any]:
        """Refresh joint and arm poses directly from KSystem over the live action channel."""
        if self.control_pair is None:
            raise RuntimeError("sync_state() requires a live controller connection")
        action = self.control_pair.action
        with action.lock:
            status = action.client.request("get_status")
            info = action.client.request("get_robot_info")
        check_operator_stop(status)
        self.obs["joints"] = list(info["motor_angles_rad"])
        for side, arm_info in zip(ARM_NAMES, info["arms"]):
            opening = self.gripper_mappers[side].observe(arm_info["gripper_angle"])
            self.obs["arms"][side].update(
                base_T_ee_xyz_m_xyzw=list(arm_info["ee_xquat_in_base"]),
                opening=opening,
                grasped=bool(arm_info["grasped"]),
            )
        self.camera_joints = tuple(float(v) for v in self.obs["joints"])
        self.cams = self._build_cameras()
        return status

    def _send(
        self,
        arm: str,
        build: Callable[[SimpleNamespace, np.ndarray, Sequence[float]], dict[str, Any]],
        dry_run: bool,
    ) -> SimpleNamespace:
        idx = resolve_arm_id(arm)
        side = ARM_NAMES[idx]
        if self.control_pair is None or dry_run:
            joints = self.obs["joints"]
            packet = build(
                getattr(self.state(), side),
                arm_base_in_base(joints, self.chain),
                self._arm_joint_angles(side, joints),
            )
            return SimpleNamespace(
                executed=False,
                request=packet,
                reached=None,
                ok=None,
            )

        action = self.control_pair.action
        with action.lock:
            if not self.control_pair.stop.healthy:
                raise RuntimeError("Reserved Stop channel unavailable; no action dispatched")
            client = action.client
            status = client.request("get_status")
            check_operator_stop(status)
            info = client.request("get_robot_info")
            arm_before = info["arms"][idx]
            before_opening = self.gripper_mappers[side].observe(arm_before["gripper_angle"])
            state = read_arm_state(
                arm_before["ee_xquat_in_base"],
                before_opening,
                arm_before["grasped"],
                profile=self.profile,
                arm=side,
            )
            packet = build(
                state,
                pose_to_matrix(info["arm_base_xquat_in_base"]),
                arm_before["qpos"],
            )
            try:
                receipt = client.request(
                    "execute_manipulation", packet, write=True, timeout=90.0
                )
            except DispatchRejected as exc:
                return SimpleNamespace(
                    executed=False,
                    ok=False,
                    reached=False,
                    rejected=str(exc),
                    request=packet,
                )
            except (KeyboardInterrupt, Exception):
                # A lost result cannot be replayed; immediately cancel via the isolated stop session.
                self.control_pair.cancel(
                    reason=self._cancel_reason,
                    arm_id=idx,
                    timeout=3.0,
                )
                raise
            feedback = client.request("get_robot_info")
            arm_after = feedback["arms"][idx]

        after_opening = self.gripper_mappers[side].observe(arm_after["gripper_angle"])
        measured = read_arm_state(
            arm_after["ee_xquat_in_base"],
            after_opening,
            arm_after["grasped"],
            profile=self.profile,
            arm=side,
        )
        result = receipt["result"]
        resources = result.get("resources", [])
        measured.request = packet
        measured.executed = did_execute(packet, result)
        measured.receipt = receipt
        targets = [
            r["target_reached"]
            for r in resources
            if r.get("target_reached") is not None
        ]
        measured.reached = all(targets) if targets else None
        measured.ok = result["status"] == 0 and not any(
            r.get("status") or r.get("stopped_by_force") for r in resources
        )
        self.obs["joints"] = list(feedback["motor_angles_rad"])
        self.obs["arms"][side].update(
            base_T_ee_xyz_m_xyzw=list(arm_after["ee_xquat_in_base"]),
            opening=measured.opening,
            grasped=measured.holding,
        )
        return measured

    def build_gripper_command(
        self, arm: str, opening: float | int | str
    ) -> dict[str, Any]:
        idx = resolve_arm_id(arm)
        side = ARM_NAMES[idx]
        cfg = self.profile.grippers[side]
        return build_gripper_request(
            idx,
            opening,
            mapper=self.gripper_mappers[side],
            timeout_s=cfg.default_timeout_s,
            max_current=cfg.max_current,
            check=True,
        )

    def build_move_command(
        self,
        arm: str,
        table_T_grasp: np.ndarray,
        arm_base_matrix: np.ndarray,
        q_ref: Sequence[float],
        *,
        grip_opening: float | int | str | None = None,
    ) -> dict[str, Any]:
        return build_grasp_move_request(
            arm,
            table_T_grasp,
            arm_base_in_base=arm_base_matrix,
            q_ref=q_ref,
            profile=self.profile,
            grip_opening=grip_opening,
        )

    def gripper(
        self,
        arm: str,
        opening: float | int | str,
        *,
        dry_run: bool = False,
    ) -> SimpleNamespace:
        return self._send(
            arm,
            lambda *_: self.build_gripper_command(arm, opening),
            dry_run,
        )

    def goto(
        self,
        arm: str,
        xyz: Sequence[float] | None = None,
        *,
        by: Sequence[float] | None = None,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        grip: float | int | str | None = None,
        path: str = "auto",
        dry_run: bool = False,
    ) -> SimpleNamespace:
        if path not in ("line", "auto"):
            raise ValueError("Only linear KSystem planning is supported")

        def build(
            state: SimpleNamespace, base_T_arm: np.ndarray, q: Sequence[float]
        ) -> dict[str, Any]:
            point = np.array(
                state.at if xyz is None else tuple(xyz), dtype=float
            )
            if by is not None:
                point = point + np.asarray(by, dtype=float)
            angles = [
                old if new is None else float(new)
                for old, new in zip(state.angles, (pitch, yaw, roll))
            ]
            goal = grasp_pose_in_table(point, angles[0], angles[1], angles[2])
            return self.build_move_command(
                arm,
                goal,
                base_T_arm,
                q,
                grip_opening=grip,
            )

        return self._send(arm, build, dry_run)

    def home(
        self, arm: str = "both", *, dry_run: bool = False
    ) -> dict[str, SimpleNamespace]:
        out: dict[str, SimpleNamespace] = {}
        sides = ARM_NAMES if arm == "both" else (ARM_NAMES[resolve_arm_id(arm)],)
        for side in sides:
            start = getattr(self.start, side)
            pitch, yaw, roll = start.angles
            out[side] = self.goto(
                side,
                start.at,
                pitch=pitch,
                yaw=yaw,
                roll=roll,
                dry_run=dry_run,
            )
            if out[side].ok is False:
                break
        return out


__all__ = [
    "OperatorStop",
    "X1RobotBackend",
    "camera_name",
    "read_arm_state",
]
