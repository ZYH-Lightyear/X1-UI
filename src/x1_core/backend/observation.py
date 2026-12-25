"""640x480 letterbox RGB, rescaled K, world_T_camera, and registered depth observation export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from x1_core.kinematics.cameras import letterbox_image
from x1_core.kinematics.grippers import ARM_NAMES
from x1_core.kinematics.transforms import KinematicChain, pose_to_matrix
from x1_core.profile import RobotProfile


DEFAULT_CANVAS_WH: tuple[int, int] = (640, 480)


def export_letterbox_observation(
    folder: str | Path,
    task: str,
    robot: Any,
    *,
    profile: RobotProfile | None = None,
    canvas_wh: tuple[int, int] = DEFAULT_CANVAS_WH,
) -> dict[str, Any]:
    """Export 640x480 letterboxed RGB views, rescaled camera ``K``, ``world_T_camera``,
    registered ``head_mm.npy`` content ``rect=[x, y, w, h]``, and ``observation.json``.
    """
    dest = Path(folder)
    dest.mkdir(parents=True, exist_ok=True)

    resolved_profile: RobotProfile | None = (
        profile if profile is not None else getattr(robot, "profile", None)
    )
    if resolved_profile is None:
        raise ValueError("export_letterbox_observation requires robot.profile or explicit profile")

    chain: KinematicChain | None = getattr(robot, "chain", None)
    if chain is None and resolved_profile.calibrations.kinematic_chain_path is not None:
        chain = KinematicChain.from_profile(resolved_profile)

    world_from_base = resolved_profile.table.world_from_base()
    obs = robot.obs
    data: dict[str, Any] = {
        "instruction": task,
        "machine_id": resolved_profile.machine_id,
        "arms": {},
        "cameras": {},
    }
    if resolved_profile.table.table_z_m is not None:
        data["table_z_m"] = float(resolved_profile.table.table_z_m)

    for idx, side in enumerate(ARM_NAMES):
        arm_cfg = resolved_profile.arms[side]
        if arm_cfg.ee_to_grasp is None:
            raise ValueError(
                f"Profile {resolved_profile.profile_id!r} arm {side!r} has no ee_to_grasp transform"
            )
        read = obs["arms"][side]
        tcp = (
            world_from_base
            @ pose_to_matrix(read["base_T_ee_xyz_m_xyzw"])
            @ arm_cfg.ee_to_grasp.as_matrix()
        )
        if chain is not None:
            arm_indices = (
                chain.left_arm_indices if side == "left" else chain.right_arm_indices
            )
            joints = [float(obs["joints"][i]) for i in arm_indices]
        else:
            joints = [float(v) for v in obs["joints"][8 * idx : 8 * idx + 7]]
        data["arms"][side] = {
            "tcp": tcp.tolist(),
            "joints": joints,
            "opening": float(read["opening"]),
            "holding": bool(read["grasped"]),
        }

    depth = getattr(robot, "depth", None)
    for name, image in robot.images.items():
        cam = robot.cams[name]
        frame, affine, rect = letterbox_image(image, canvas_wh)
        frame.save(dest / f"{name}.png")
        data["cameras"][name] = {
            "K": (affine @ cam.K).tolist(),
            "T": cam.world_T_camera.tolist(),
        }
        if name == "head" and depth is not None:
            # Use the exact RGB content rectangle, excluding letterbox padding.
            np.save(dest / "head_mm.npy", depth["mm"], allow_pickle=False)
            data["head_depth"] = {
                "rect": list(rect),
                "stamp": int(depth["stamp"]),
            }

    (dest / "observation.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8"
    )
    return data


__all__ = [
    "DEFAULT_CANVAS_WH",
    "export_letterbox_observation",
]
