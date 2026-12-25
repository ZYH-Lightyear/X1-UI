"""Pinhole camera projection, pixel-center intrinsics scaling, letterbox transforms,
plane intersection / two-view triangulation, and RGB-D depth back-projection.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from PIL import Image

from x1_core.kinematics.transforms import (
    KinematicChain,
    head_camera_in_base,
    require_finite_array,
    wrist_camera_in_base,
)


@dataclass(frozen=True)
class Spot:
    """3D point estimate in metres, with optional two-ray triangulation gap in millimetres."""

    xyz: tuple[float, float, float]
    gap_mm: float | None = None

    def __iter__(self) -> Iterator[float]:
        return iter(self.xyz)


def scale_intrinsics_pixel_center(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    source_wh: Sequence[int | float],
    target_wh: Sequence[int | float],
) -> np.ndarray:
    """Scale pinhole intrinsics preserving pixel-center coordinates ``(cx + 0.5) * s - 0.5``."""
    src = require_finite_array(source_wh, (2,))
    dst = require_finite_array(target_wh, (2,))
    if np.any(src <= 0) or np.any(dst <= 0):
        raise ValueError("Image dimensions must be positive")
    sx, sy = float(dst[0] / src[0]), float(dst[1] / src[1])
    return np.array(
        [
            [sx * float(fx), 0.0, sx * (float(cx) + 0.5) - 0.5],
            [0.0, sy * float(fy), sy * (float(cy) + 0.5) - 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def letterbox_transform(
    source_wh: tuple[int, int],
    canvas_wh: tuple[int, int] = (640, 480),
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Compute pixel-center affine ``K`` update matrix and content rect ``(x, y, w, h)`` for letterboxing."""
    src_w, src_h = int(source_wh[0]), int(source_wh[1])
    dst_w, dst_h = int(canvas_wh[0]), int(canvas_wh[1])
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError("Letterbox dimensions must be positive integers")
    scale = min(dst_w / src_w, dst_h / src_h)
    w, h = round(src_w * scale), round(src_h * scale)
    x, y = (dst_w - w) // 2, (dst_h - h) // 2
    sx, sy = w / src_w, h / src_h
    affine = np.array(
        [
            [sx, 0.0, x + (sx - 1.0) / 2.0],
            [0.0, sy, y + (sy - 1.0) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    return affine, (x, y, w, h)


def letterbox_image(
    image: Image.Image,
    canvas_wh: tuple[int, int] = (640, 480),
) -> tuple[Image.Image, np.ndarray, tuple[int, int, int, int]]:
    """Resize and pad ``image`` onto a black ``canvas_wh`` RGB frame, returning ``(frame, K_affine, rect)``."""
    affine, (x, y, w, h) = letterbox_transform(image.size, canvas_wh)
    canvas = Image.new("RGB", canvas_wh)
    canvas.paste(image.resize((w, h), Image.Resampling.LANCZOS), (x, y))
    return canvas, affine, (x, y, w, h)


def unpad_letterbox_pixels_to_grid(
    pixels: Any,
    rect: Sequence[int | float],
    grid_shape_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Map letterboxed canvas pixels ``(u, v)`` into integer ``(col, row)`` indices on a depth grid."""
    uv = np.asarray(pixels, dtype=float).reshape(-1, 2)
    r = require_finite_array(rect, (4,))
    offset = r[:2]
    grid_wh = np.array([grid_shape_hw[1], grid_shape_hw[0]], dtype=float)
    scale = grid_wh / r[2:]
    ij = np.rint((uv - offset + 0.5) * scale - 0.5).astype(int)
    valid = ((ij >= 0) & (ij < grid_wh.astype(int))).all(axis=1)
    return ij, valid


@dataclass
class CameraModel:
    """Calibrated pinhole camera with ``K`` (3x3), ``world_T_camera`` (4x4), and ``size`` ``(w, h)``."""

    K: np.ndarray
    world_T_camera: np.ndarray
    size: tuple[int, int]

    def __post_init__(self) -> None:
        self.K = require_finite_array(self.K, (3, 3))
        self.world_T_camera = require_finite_array(self.world_T_camera, (4, 4))
        self.size = (int(self.size[0]), int(self.size[1]))

    @property
    def position(self) -> np.ndarray:
        return self.world_T_camera[:3, 3]

    @property
    def optical_axis(self) -> np.ndarray:
        return self.world_T_camera[:3, 2]

    def ray(self, pixel: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(camera_origin_world, unit_direction_world)`` through ``pixel = (u, v)``."""
        T = self.world_T_camera
        v = T[:3, :3] @ np.linalg.solve(self.K, [float(pixel[0]), float(pixel[1]), 1.0])
        return T[:3, 3], v / np.linalg.norm(v)

    def rays(self, pixels: Any) -> np.ndarray:
        """Vectorized unit rays in world frame for an ``(N, 2)`` array of ``(u, v)`` pixels."""
        uv = np.asarray(pixels, dtype=float).reshape(-1, 2)
        hom = np.column_stack([uv, np.ones(len(uv), dtype=float)])
        cam_dirs = np.linalg.solve(self.K, hom.T).T
        world_dirs = cam_dirs @ self.world_T_camera[:3, :3].T
        norms = np.linalg.norm(world_dirs, axis=1, keepdims=True)
        return world_dirs / norms

    def project(self, xyz: Sequence[float]) -> tuple[float, float] | None:
        """Project world point ``xyz`` to ``(u, v)``, or ``None`` if at/behind the camera plane."""
        T = self.world_T_camera
        p = self.K @ T[:3, :3].T @ (np.asarray(xyz, dtype=float) - T[:3, 3])
        if p[2] <= 0.0:
            return None
        uv = (p[:2] / p[2]).tolist()
        return (float(uv[0]), float(uv[1]))

    def project_in_bounds(self, xyz: Sequence[float]) -> tuple[float, float] | None:
        """Project world point ``xyz`` to ``(u, v)`` only if inside ``0 <= u < width, 0 <= v < height``."""
        uv = self.project(xyz)
        if uv is not None and 0.0 <= uv[0] < self.size[0] and 0.0 <= uv[1] < self.size[1]:
            return uv
        return None

    def locate(
        self,
        uv: Sequence[float],
        *,
        z: float | None = None,
        pair: tuple[CameraModel, Sequence[float]] | None = None,
    ) -> Spot:
        return locate(self, uv, z=z, pair=pair)


def locate(
    cam: CameraModel,
    uv: Sequence[float],
    *,
    z: float | None = None,
    pair: tuple[CameraModel, Sequence[float]] | None = None,
) -> Spot:
    """Intersect ray with horizontal plane ``Z = z`` or triangulate midpoint with a second view."""
    origin, ray = cam.ray(uv)
    if (z is None) == (pair is None):
        raise ValueError("Use either z or pair")
    if pair is None:
        assert z is not None
        if ray[2] == 0.0 or (z - origin[2]) / ray[2] <= 0.0:
            raise ValueError("Plane not visible along ray")
        hit = origin + ray * ((z - origin[2]) / ray[2])
        return Spot(tuple(float(c) for c in hit.tolist()), None)  # type: ignore[arg-type]
    other_cam, other_uv = pair
    other_origin, other_ray = other_cam.ray(other_uv)
    ts, _, rank, _ = np.linalg.lstsq(
        np.column_stack([ray, -other_ray]),
        other_origin - origin,
        rcond=None,
    )
    if rank < 2 or min(ts) <= 0.0:
        raise ValueError("No finite point in front of both cameras")
    a = origin + ray * ts[0]
    b = other_origin + other_ray * ts[1]
    mid = ((a + b) / 2.0).tolist()
    gap_mm = float(np.linalg.norm(a - b) * 1000.0)
    return Spot((float(mid[0]), float(mid[1]), float(mid[2])), gap_mm)


def build_observation_cameras(
    image_sizes_wh: Mapping[str, tuple[int, int]],
    *,
    joints: Sequence[float],
    arm_ee_poses_in_base: Mapping[str, Sequence[float]],
    chain: KinematicChain,
    camera_calibration: Mapping[str, Any],
    world_from_base: np.ndarray,
    head_depth: Mapping[str, Any] | None = None,
) -> dict[str, CameraModel]:
    """Construct ``CameraModel`` instances for ``head``, ``left_wrist``, and ``right_wrist``."""
    w_T_b = require_finite_array(world_from_base, (4, 4))
    extrinsics = camera_calibration["extrinsics"]
    intrinsics_map = camera_calibration["intrinsics"]
    default_source_wh = camera_calibration["source_wh"]

    result: dict[str, CameraModel] = {}
    for name, size_wh in image_sizes_wh.items():
        if name == "head":
            base_T_cam = head_camera_in_base(joints, chain, extrinsics["head"])
        else:
            arm_side = name.split("_")[0]
            base_T_cam = wrist_camera_in_base(
                arm_ee_poses_in_base[arm_side],
                extrinsics[arm_side + "_hand"],
            )

        if name == "head" and head_depth is not None:
            raw_intr = head_depth["intrinsics"]
            if isinstance(raw_intr, Mapping):
                fx, fy, cx, cy = raw_intr["fx"], raw_intr["fy"], raw_intr["cx"], raw_intr["cy"]
            else:
                fx, fy, cx, cy = raw_intr[0], raw_intr[1], raw_intr[2], raw_intr[3]
            mm = head_depth["mm"]
            source_wh: Sequence[int | float] = (mm.shape[1], mm.shape[0])
        else:
            k = intrinsics_map[name]
            fx, fy, cx, cy = k["fx"], k["fy"], k["cx"], k["cy"]
            source_wh = default_source_wh

        K = scale_intrinsics_pixel_center(fx, fy, cx, cy, source_wh, size_wh)
        result[name] = CameraModel(K=K, world_T_camera=w_T_b @ base_T_cam, size=size_wh)
    return result


def pixel_to_3d(
    depth_m: np.ndarray,
    u: int,
    v: int,
    intrinsics: Mapping[str, float],
    *,
    camera_to_base: np.ndarray | None = None,
) -> np.ndarray:
    """Back-project depth pixel ``(u, v)`` (metres) to 3D optical (or base) coordinates.

    Rejects out-of-bounds pixels and zero/NaN/negative depths without interpolation.
    """
    if depth_m.ndim != 2 or not (0 <= u < depth_m.shape[1] and 0 <= v < depth_m.shape[0]):
        raise ValueError("Pixel must lie in the depth grid")
    z = float(depth_m[v, u])
    if not math.isfinite(z) or z <= 0.0:
        raise ValueError("Invalid depth; no interpolation or invented point")
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])
    xyz = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=float)
    if camera_to_base is not None:
        T = require_finite_array(camera_to_base, (4, 4))
        xyz = T[:3, :3] @ xyz + T[:3, 3]
    return xyz


def project_resized_head_depth_pixel(
    depth_mm: np.ndarray,
    intrinsics_4: Sequence[float],
    joints: Sequence[float],
    uv: Sequence[float],
    image_size_wh: Sequence[int | float],
    *,
    chain: KinematicChain,
    head_extrinsics: Mapping[str, Any],
    world_from_base: np.ndarray,
) -> Spot:
    """Back-project a pixel ``uv`` on a resized RGB head frame through its paired millimetre depth map."""
    fx, fy, cx, cy = [float(v) for v in intrinsics_4]
    h, w = depth_mm.shape
    size = require_finite_array(image_size_wh, (2,))
    u, v = (np.asarray(uv, dtype=float) + 0.5) * [w / size[0], h / size[1]] - 0.5
    x, y = round(float(u)), round(float(v))
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("Outside depth map")
    z = int(depth_mm[y, x]) * 0.001
    if not z:
        raise ValueError("No depth at this pixel")
    w_T_b = require_finite_array(world_from_base, (4, 4))
    p = (
        w_T_b
        @ head_camera_in_base(joints, chain, head_extrinsics)
        @ np.array([(u - cx) * z / fx, (v - cy) * z / fy, z, 1.0], dtype=float)
    )
    return Spot((float(p[0]), float(p[1]), float(p[2])), None)


class RegisteredHeadDepth:
    """Registered optical-axis depth back-projector for letterboxed RGB model frames."""

    def __init__(
        self,
        camera: CameraModel,
        depth_mm: np.ndarray,
        rect_xywh: Sequence[int | float],
    ) -> None:
        self.camera = camera
        self.depth_mm = depth_mm
        self.rect = tuple(float(v) for v in require_finite_array(rect_xywh, (4,)).tolist())

    def points(self, pixels: Any) -> np.ndarray:
        uv = np.asarray(pixels, dtype=float).reshape(-1, 2)
        ij, valid = unpad_letterbox_pixels_to_grid(uv, self.rect, self.depth_mm.shape)
        x, y = ij[valid].T
        z = self.depth_mm[y, x].astype(float) * 0.001
        good = np.isfinite(z) & (z > 0.0)
        if not np.any(good):
            return np.empty((0, 3), dtype=float)
        rays = self.camera.rays(uv[valid][good])
        return (
            self.camera.position
            + rays * (z[good] / (rays @ self.camera.optical_axis))[:, None]
        )

    def spot(self, pixel: Sequence[float]) -> Spot | None:
        hits = self.points([pixel])
        if len(hits) == 0:
            return None
        pt = hits[0].tolist()
        return Spot((float(pt[0]), float(pt[1]), float(pt[2])), None)
