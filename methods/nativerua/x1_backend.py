"""X1 hardware binding for the upstream Native-RUA bimanual runtime.

Built strictly on ``x1_core.backend`` and ``x1_core.services`` with zero imports
from ``methods.riemann`` or ``integration``. Preserves NativeRUA's ``base_link``
``T_base_cam = inv(WORLD_FROM_BASE) @ cam.world_T_camera`` and ``target_xyz``
conversion convention.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from x1_core.backend import MonitorClient, X1RobotBackend
from x1_core.kinematics.grippers import ARM_NAMES
from x1_core.kinematics.requests import build_go_home
from x1_core.kinematics.transforms import (
    KinematicChain,
    grasp_pose_in_table,
    make_transform,
)
from x1_core.profile import ENV_ROBOT, RobotProfile, load_profile
from x1_core.remote.channels import DirectControlPair
from x1_core.services import (
    ServiceConfig,
    activate_third_party_source,
    load_services_config,
)

try:
    import nativerua  # noqa: F401
except ImportError:
    activate_third_party_source("nativerua", "src")

from nativerua.adapters.tianji_robot.host_runtime import (
    BimanualHostRuntime,
    RawObservation,
)
from nativerua.adapters.tianji_robot.run_agent import (
    CommandGate,
    QwenVLLMClient,
    run_episode,
)
from nativerua.adapters.tianji_robot.schema import (
    ArmSnapshot,
    CameraCalibration,
    ReceiptStatus,
)


DEFAULT_MODEL_NAME = "NativeRUA-9B-RoboDojo"


def arm_states(
    obs: Mapping[str, Any],
    *,
    chain: KinematicChain | None = None,
) -> dict[str, ArmSnapshot]:
    arms: dict[str, ArmSnapshot] = {}
    for idx, side in enumerate(ARM_NAMES):
        arm_obs = obs["arms"][side]
        pose = arm_obs["base_T_ee_xyz_m_xyzw"]
        rpy = Rotation.from_quat(pose[3:]).as_euler("xyz", degrees=True)
        if chain is not None:
            indices = (
                chain.left_arm_indices
                if side == "left"
                else chain.right_arm_indices
            )
            joints_rad = [float(obs["joints"][j]) for j in indices]
        else:
            joints_rad = [float(v) for v in obs["joints"][8 * idx : 8 * idx + 7]]
        arms[side] = ArmSnapshot(
            arm=side,
            joints_deg=tuple(np.degrees(joints_rad).tolist()),
            tcp_xyz=(float(pose[0]), float(pose[1]), float(pose[2])),
            tcp_rpy_deg=tuple(float(v) for v in rpy.tolist()),
            holding=bool(arm_obs["grasped"]),
            # Upstream normalized-opening fallback (80 mm * opening), for observation only.
            gripper_width_m=0.08 * float(arm_obs["opening"]),
        )
    return arms


class X1Backend(X1RobotBackend):
    """RGB-only ``base_link`` NativeRUA backend over ``X1RobotBackend``."""

    def __init__(
        self,
        profile: RobotProfile | str | Path | None = None,
        *,
        live: bool = False,
        sample: tuple[Any, ...] | None = None,
        monitor_client: MonitorClient | None = None,
        services: ServiceConfig | None = None,
        control_pair_factory: Callable[[RobotProfile], DirectControlPair] = DirectControlPair,
    ) -> None:
        resolved_profile = (
            profile
            if isinstance(profile, RobotProfile)
            else load_profile(
                profile
                if profile is not None
                else os.environ.get(ENV_ROBOT, "x1_311_v3")
            )
        )
        super().__init__(
            resolved_profile,
            live=live,
            sample=sample,
            require_rgbd=False,
            monitor_client=monitor_client,
            services=services,
            control_pair_factory=control_pair_factory,
            cancel_reason="nativerua_user_stop",
        )

    def refresh(
        self,
        sample: tuple[Any, ...] | None = None,
        *,
        rgbd: bool | None = False,
    ) -> None:
        super().refresh(sample, rgbd=False if rgbd is None else rgbd)

    def capture_raw(
        self, cameras: Sequence[str] | None = None
    ) -> RawObservation:
        if not self.replay:
            self.refresh(rgbd=False)
        now = time.time()
        updated_at = self.camera_calibration["extrinsics"].get(
            "updated_at", "calibrated"
        )
        rev = f"{self.profile.machine_id}/{updated_at}"
        rgb: dict[str, np.ndarray] = {}
        calibs: dict[str, CameraCalibration] = {}
        stamps: dict[str, float] = {}
        selected = list(self.images) if cameras is None else list(cameras)
        inv_world_from_base = np.linalg.inv(self.world_from_base)
        image_ages = self.obs.get("image_age_s") or {}

        for name in selected:
            cam = self.cams[name]
            rgb[name] = np.asarray(self.images[name]).copy()
            stamps[name] = now - float(image_ages.get(name) or 0.0)
            # Keep TCPs, cameras, and action targets in X1 base_link throughout.
            T_base_cam = inv_world_from_base @ cam.world_T_camera
            calibs[name] = CameraCalibration(
                camera_id=name,
                width=cam.size[0],
                height=cam.size[1],
                K=tuple(tuple(float(x) for x in row) for row in cam.K.tolist()),
                dist_coeffs=(),
                T_base_cam=tuple(
                    tuple(float(x) for x in row) for row in T_base_cam.tolist()
                ),
                calib_rev=rev,
                captured_at_s=stamps[name],
            )
        return RawObservation(
            rev, now, rgb, calibs, stamps, arm_states(self.obs, chain=self.chain)
        )

    def execute_command(
        self,
        cmd: Any,
        target_xyz: Sequence[float] | None,
    ) -> tuple[Any, str | None, dict[str, Any], dict[str, ArmSnapshot] | None]:
        side = str(cmd.arm)
        if cmd.contact_expected:
            return (
                ReceiptStatus.REJECTED,
                "KSystem has no Tianji torque-probe equivalent",
                {},
                None,
            )

        arm_cfg = self.profile.arms[side]
        if arm_cfg.ee_to_grasp is None:
            raise ValueError(
                f"Profile {self.profile.profile_id!r} arm {side!r} has no ee_to_grasp transform"
            )
        ee_grasp = arm_cfg.ee_to_grasp.as_matrix()
        xyz = np.zeros(3, dtype=float)

        def packet(
            state: Any, base_T_arm: np.ndarray, q: Sequence[float]
        ) -> dict[str, Any]:
            if cmd.action == "home":
                return build_go_home(
                    side,
                    mode=None,
                    motion_planning=None,
                    execution_policy="replace",
                )
            if cmd.rpy_deg is None:
                goal = grasp_pose_in_table(
                    self.world_from_base[:3, :3] @ xyz, *state.angles
                )
            else:
                rot = Rotation.from_euler(
                    "xyz", cmd.rpy_deg, degrees=True
                ).as_matrix()
                goal = self.world_from_base @ make_transform(rot, xyz) @ ee_grasp
            return self.build_move_command(side, goal, base_T_arm, q)

        offsets = (
            cmd.waypoints_offsets
            if cmd.action == "move_path"
            else [(0.0, 0.0, 0.0)]
        )
        result: dict[str, Any] = {}
        for offset in offsets:
            if cmd.action == "gripper":
                reply = self.gripper(
                    side, cmd.gripper_opening, dry_run=cmd.dry_run
                )
            else:
                if cmd.action != "home":
                    assert target_xyz is not None
                    xyz = np.asarray(target_xyz, dtype=float) + np.asarray(
                        offset, dtype=float
                    )
                reply = self._send(side, packet, cmd.dry_run)
            if hasattr(reply, "rejected"):
                return ReceiptStatus.REJECTED, reply.rejected, {}, None
            if not hasattr(reply, "receipt"):
                reason = (
                    "KSystem IK dry-run unavailable"
                    if cmd.dry_run
                    else "read-only observation"
                )
                return (
                    ReceiptStatus.REJECTED,
                    reason,
                    {"request": reply.request},
                    None,
                )
            result = reply.receipt["result"]
            for resource in result.get("resources", []):
                if (
                    resource.get("stopped_by_force")
                    or resource.get("current_limit_reached")
                    or resource.get("contact_detected")
                ):
                    return (
                        ReceiptStatus.PROTECTIVE_STOP,
                        resource.get("terminal_reason"),
                        result,
                        arm_states(self.obs, chain=self.chain),
                    )
            if not reply.ok:
                status = (
                    ReceiptStatus.REJECTED
                    if reply.executed is False
                    else ReceiptStatus.OUTCOME_UNKNOWN
                )
                return (
                    status,
                    result.get("code") or result.get("stage"),
                    result,
                    arm_states(self.obs, chain=self.chain),
                )
        return (
            ReceiptStatus.COMPLETED,
            "ok",
            result,
            arm_states(self.obs, chain=self.chain),
        )


def main() -> None:
    services = load_services_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument(
        "--robot",
        default=os.environ.get(ENV_ROBOT, "x1_311_v3"),
        help="Robot profile ID or JSON path (default: X1_ROBOT or x1_311_v3)",
    )
    parser.add_argument(
        "--api-base",
        default=services.nativerua_vllm_api_base,
        help="OpenAI-compatible vLLM API base URL",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help="Served model name",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send commands to the physical X1 (default is read-only)",
    )
    args = parser.parse_args()
    profile = load_profile(args.robot)
    client = QwenVLLMClient(args.api_base, args.model)
    with X1Backend(profile, live=args.live, services=services) as backend:
        runtime = BimanualHostRuntime(
            backend, gate=CommandGate(max_stale_versions=2)
        )
        trace = run_episode(runtime, client, args.task)
        print(trace.finish_payload)


if __name__ == "__main__":
    main()
