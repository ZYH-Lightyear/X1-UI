"""SE(3) homogeneous transforms, XYZW quaternions, column-major Rot6D, Flange/EE/Grasp
frame conversions, and profile-driven forward kinematics.

Conventions:
- Quaternions are always 4-element ``[x, y, z, w]`` unit vectors.
- Pose7 vectors are ``[tx, ty, tz, qx, qy, qz, qw]`` (distances in metres).
- Pose9 vectors are ``[tx, ty, tz, r11, r21, r31, r12, r22, r32]`` (column-major Rot6D:
  first two columns of the 3x3 rotation matrix concatenated).
- ``T_A_B`` maps coordinates from frame ``B`` into frame ``A``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from x1_core.profile import ArmConfig, RobotProfile


DEFAULT_BASE_R_TABLE: tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
] = (
    (0.0, 1.0, 0.0),
    (-1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
)


def require_finite_array(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    """Validate that ``value`` is a finite numeric array of exact ``shape``."""
    raw = np.asarray(value)
    if raw.dtype.kind not in "ifu" or raw.shape != shape:
        raise ValueError(f"Expected numeric shape {shape}")
    arr = raw.astype(float)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite numeric value")
    return arr


def make_transform(rotation: Any, translation: Any) -> np.ndarray:
    """Build a 4x4 SE(3) homogeneous transformation matrix from 3x3 R and 3-vector t."""
    rot = require_finite_array(rotation, (3, 3))
    trans = require_finite_array(translation, (3,))
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    return mat


def invert_transform(transform: np.ndarray) -> np.ndarray:
    """Invert a 4x4 SE(3) homogeneous transformation matrix."""
    mat = require_finite_array(transform, (4, 4))
    return np.linalg.inv(mat)


def quat_conjugate(q: Sequence[float]) -> list[float]:
    """Return the conjugate ``[-x, -y, -z, w]`` of an XYZW quaternion."""
    x, y, z, w = q
    return [-float(x), -float(y), -float(z), float(w)]


def quat_mul(a: Sequence[float], b: Sequence[float]) -> list[float]:
    """Hamilton product of two XYZW quaternions ``a * b``."""
    x, y, z, w = a
    X, Y, Z, W = b
    return [
        w * X + x * W + y * Z - z * Y,
        w * Y - x * Z + y * W + z * X,
        w * Z + x * Y - y * X + z * W,
        w * W - x * X - y * Y - z * Z,
    ]


def quat_rotate_vec(q: Sequence[float], vec3: Sequence[float]) -> list[float]:
    """Rotate a 3D vector by a unit XYZW quaternion ``q * [v, 0] * conj(q)``."""
    x, y, z, w = q
    pure = [float(vec3[0]), float(vec3[1]), float(vec3[2]), 0.0]
    return quat_mul(quat_mul([x, y, z, w], pure), [-x, -y, -z, w])[:3]


def relative_pose(parent_pose7: Sequence[float], child_pose7: Sequence[float]) -> list[float]:
    """Express ``child_pose7`` in ``parent_pose7``'s coordinate frame (exact XYZW parity)."""
    inv = [-parent_pose7[3], -parent_pose7[4], -parent_pose7[5], parent_pose7[6]]
    delta = [child_pose7[k] - parent_pose7[k] for k in range(3)] + [0.0]
    xyz = quat_mul(quat_mul(inv, delta), parent_pose7[3:])[:3]
    q = quat_mul(inv, child_pose7[3:])
    norm = math.sqrt(sum(c * c for c in q))
    return xyz + [c / norm for c in q]


def pose_to_matrix(pose7: Any) -> np.ndarray:
    """Convert ``[x, y, z, qx, qy, qz, qw]`` to a 4x4 homogeneous matrix."""
    p = require_finite_array(pose7, (7,))
    norm = float(np.linalg.norm(p[3:]))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError("Expected unit XYZW quaternion")
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = Rotation.from_quat(p[3:]).as_matrix()
    mat[:3, 3] = p[:3]
    return mat


def matrix_to_pose(transform: Any) -> list[float]:
    """Convert a 4x4 homogeneous matrix to ``[x, y, z, qx, qy, qz, qw]``."""
    mat = require_finite_array(transform, (4, 4))
    return np.r_[mat[:3, 3], Rotation.from_matrix(mat[:3, :3]).as_quat()].tolist()


def rot6d_to_matrix(rot6: Any) -> np.ndarray:
    """Decode column-major Rot6D ``[c0_x, c0_y, c0_z, c1_x, c1_y, c1_z]`` to 3x3 SO(3).

    Enforces unit-length and orthogonality within 1e-3 tolerance before correcting
    floating-point drift via Gram-Schmidt.
    """
    r = require_finite_array(rot6, (6,))
    a, b = r[:3], r[3:6]
    if (
        abs(float(np.linalg.norm(a)) - 1.0) > 1e-3
        or abs(float(np.linalg.norm(b)) - 1.0) > 1e-3
        or abs(float(a @ b)) > 1e-3
    ):
        raise ValueError("Invalid rot6d columns: must be unit and orthogonal")
    a = a / np.linalg.norm(a)
    b = b - a * (a @ b)
    b = b / np.linalg.norm(b)
    return np.column_stack([a, b, np.cross(a, b)])


def matrix_to_rot6d(rotation: Any) -> list[float]:
    """Encode a 3x3 rotation matrix to column-major Rot6D ``[*R[:, 0], *R[:, 1]]``."""
    rot = require_finite_array(rotation, (3, 3))
    return np.r_[rot[:, 0], rot[:, 1]].tolist()


def pose9_to_matrix(pose9_vec: Any) -> np.ndarray:
    """Convert ``[x, y, z, *col0, *col1]`` to a 4x4 homogeneous matrix."""
    p = require_finite_array(pose9_vec, (9,))
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = rot6d_to_matrix(p[3:9])
    mat[:3, 3] = p[:3]
    return mat


def matrix_to_pose9(transform: Any) -> list[float]:
    """Convert a 4x4 homogeneous matrix to ``[x, y, z, *col0, *col1]``."""
    mat = require_finite_array(transform, (4, 4))
    return np.r_[mat[:3, 3], mat[:3, 0], mat[:3, 1]].tolist()


def quat_to_rpy_xyz(quat_xyzw: Sequence[float]) -> list[float]:
    """Convert unit XYZW quaternion to extrinsic ``[roll, pitch, yaw]`` in radians."""
    q = require_finite_array(quat_xyzw, (4,))
    norm = float(np.linalg.norm(q))
    if not (0.99 < norm < 1.01):
        raise ValueError("Invalid measured quaternion")
    x, y, z, w = (q / norm).tolist()
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return [roll, pitch, yaw]


def rpy_xyz_to_quat(rpy_rad: Sequence[float]) -> list[float]:
    """Convert extrinsic ``[roll, pitch, yaw]`` (radians) to unit XYZW quaternion."""
    angles = require_finite_array(rpy_rad, (3,))
    r, p, y = (angles * 0.5).tolist()
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def table_to_base_transform(
    origin_in_base: Sequence[float] = (0.0, 0.0, 0.0),
    base_r_table: Any = DEFAULT_BASE_R_TABLE,
) -> np.ndarray:
    """Return ``base_T_table`` mapping virtual table coordinates (right, forward, up) into ``base_link``."""
    return make_transform(base_r_table, origin_in_base)


def world_from_base_transform(
    origin_in_base: Sequence[float] = (0.0, 0.0, 0.0),
    base_r_table: Any = DEFAULT_BASE_R_TABLE,
) -> np.ndarray:
    """Return ``table_T_base`` (world-from-base transform)."""
    return np.linalg.inv(table_to_base_transform(origin_in_base, base_r_table))


def grasp_pose_in_table(
    xyz: Sequence[float],
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
) -> np.ndarray:
    """Build Riemann grasp frame ``table_T_grasp`` (+X along fingers, +Y closing axis)."""
    pos = require_finite_array(xyz, (3,))
    rot = Rotation.from_euler(
        "ZYX",
        [90.0 + float(yaw_deg), float(pitch_deg), float(roll_deg)],
        degrees=True,
    ).as_matrix()
    return make_transform(rot, pos)


@dataclass(frozen=True)
class GraspPoseReading:
    xyz: tuple[float, float, float]
    angles_deg: tuple[float, float, float]
    world_T_grasp: np.ndarray


def decode_grasp_pose(
    ee_pose7_in_base: Sequence[float],
    *,
    world_from_base: np.ndarray,
    ee_to_grasp: np.ndarray,
) -> GraspPoseReading:
    """Decode measured ``base_T_ee`` into world/table grasp coordinates and ``(pitch, yaw, roll)`` deg."""
    w_T_b = require_finite_array(world_from_base, (4, 4))
    e_T_g = require_finite_array(ee_to_grasp, (4, 4))
    T = w_T_b @ pose_to_matrix(ee_pose7_in_base) @ e_T_g
    heading, pitch, roll = Rotation.from_matrix(T[:3, :3]).as_euler("ZYX", degrees=True)
    xyz = (float(T[0, 3]), float(T[1, 3]), float(T[2, 3]))
    angles = (float(pitch), float((heading + 90.0) % 360.0 - 180.0), float(roll))
    return GraspPoseReading(xyz=xyz, angles_deg=angles, world_T_grasp=T)


def grasp_goal_to_arm_base_xquat(
    table_T_grasp: np.ndarray,
    *,
    base_T_table: np.ndarray,
    base_T_arm_base: np.ndarray,
    ee_T_grasp: np.ndarray,
) -> tuple[list[float], list[float]]:
    """Convert ``table_T_grasp`` goal into KSystem ``arm_base_link`` EE target ``(xyz, quat_xyzw)``."""
    T = (
        np.linalg.inv(require_finite_array(base_T_arm_base, (4, 4)))
        @ require_finite_array(base_T_table, (4, 4))
        @ require_finite_array(table_T_grasp, (4, 4))
        @ np.linalg.inv(require_finite_array(ee_T_grasp, (4, 4)))
    )
    return T[:3, 3].tolist(), Rotation.from_matrix(T[:3, :3]).as_quat().tolist()


class FrameMapper:
    """Bidirectional Flange <-> EE <-> Grasp TCP rigid frame mapper for one arm."""

    def __init__(self, arm_config: ArmConfig) -> None:
        self.arm_config = arm_config
        self.flange_T_ee = pose_to_matrix(arm_config.flange_to_ee_xyzw)
        self.ee_T_flange = np.linalg.inv(self.flange_T_ee)
        self.native_T_base = pose_to_matrix(arm_config.base_in_native_xyzw)
        self.base_T_native = np.linalg.inv(self.native_T_base)
        self.ee_T_grasp = (
            arm_config.ee_to_grasp.as_matrix() if arm_config.ee_to_grasp is not None else None
        )
        self.grasp_T_ee = np.linalg.inv(self.ee_T_grasp) if self.ee_T_grasp is not None else None

    def observe(self, ee_in_base_pose7: Sequence[float]) -> list[float]:
        """Convert KSystem ``base_T_ee`` (pose7) to native ``native_T_flange`` (pose9 Rot6D)."""
        return matrix_to_pose9(
            self.native_T_base @ pose_to_matrix(ee_in_base_pose7) @ self.ee_T_flange
        )

    def target(self, flange_in_native_pose9: Sequence[float]) -> list[float]:
        """Convert native ``native_T_flange`` (pose9 Rot6D) to KSystem ``base_T_ee`` (pose7)."""
        return matrix_to_pose(
            self.base_T_native @ pose9_to_matrix(flange_in_native_pose9) @ self.flange_T_ee
        )

    def ee_to_flange_pose7(self, ee_in_base_pose7: Sequence[float]) -> list[float]:
        """Convert ``base_T_ee`` (pose7) to ``base_T_flange`` (pose7)."""
        return matrix_to_pose(pose_to_matrix(ee_in_base_pose7) @ self.ee_T_flange)

    def flange_to_ee_pose7(self, flange_in_base_pose7: Sequence[float]) -> list[float]:
        """Convert ``base_T_flange`` (pose7) to ``base_T_ee`` (pose7)."""
        return matrix_to_pose(pose_to_matrix(flange_in_base_pose7) @ self.flange_T_ee)

    def ee_to_grasp_matrix(
        self,
        ee_in_base_pose7: Sequence[float],
        *,
        world_from_base: np.ndarray | None = None,
    ) -> np.ndarray:
        """Convert ``base_T_ee`` (pose7) to ``world_T_grasp`` (or ``base_T_grasp`` if world_from_base is None)."""
        if self.ee_T_grasp is None:
            raise ValueError(
                f"Arm {self.arm_config.ee_frame!r} has no ee_to_grasp transform configured"
            )
        T = pose_to_matrix(ee_in_base_pose7) @ self.ee_T_grasp
        if world_from_base is not None:
            T = require_finite_array(world_from_base, (4, 4)) @ T
        return T

    def grasp_to_ee_pose7(
        self,
        grasp_matrix: np.ndarray,
        *,
        world_from_base: np.ndarray | None = None,
    ) -> list[float]:
        """Convert ``world_T_grasp`` (or ``base_T_grasp``) 4x4 matrix to ``base_T_ee`` (pose7)."""
        if self.grasp_T_ee is None:
            raise ValueError(
                f"Arm {self.arm_config.ee_frame!r} has no ee_to_grasp transform configured"
            )
        T = require_finite_array(grasp_matrix, (4, 4))
        if world_from_base is not None:
            T = np.linalg.inv(require_finite_array(world_from_base, (4, 4))) @ T
        return matrix_to_pose(T @ self.grasp_T_ee)


@dataclass(frozen=True)
class KinematicJoint:
    name: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float] | None
    motor_index: int | None


@dataclass(frozen=True)
class KinematicChain:
    model_name: str
    root_frame: str
    arm_base_frame: str
    total_motors: int
    head_yaw_index: int
    head_pitch_index: int
    left_arm_indices: tuple[int, ...]
    right_arm_indices: tuple[int, ...]
    joints_by_child: dict[str, KinematicJoint]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> KinematicChain:
        layout = data.get("joint_layout")
        if not isinstance(layout, Mapping):
            raise ValueError("Kinematic chain JSON missing 'joint_layout'")
        raw_joints = data.get("joints")
        if not isinstance(raw_joints, list) or not raw_joints:
            raise ValueError("Kinematic chain JSON missing 'joints' list")
        by_child: dict[str, KinematicJoint] = {}
        for j in raw_joints:
            xyz = require_finite_array(j["xyz"], (3,))
            rpy = require_finite_array(j["rpy"], (3,))
            axis_raw = j.get("axis")
            axis = (
                tuple(float(v) for v in require_finite_array(axis_raw, (3,)).tolist())
                if axis_raw is not None
                else None
            )
            motor_idx = j.get("motor_index")
            if motor_idx is not None and (isinstance(motor_idx, bool) or not isinstance(motor_idx, int)):
                raise ValueError(f"Invalid motor_index on joint {j.get('name')!r}")
            joint = KinematicJoint(
                name=str(j["name"]),
                parent=str(j["parent"]),
                child=str(j["child"]),
                xyz=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
                rpy=(float(rpy[0]), float(rpy[1]), float(rpy[2])),
                axis=(axis[0], axis[1], axis[2]) if axis is not None else None,
                motor_index=motor_idx,
            )
            if joint.child in by_child:
                raise ValueError(f"Duplicate child link in kinematic tree: {joint.child!r}")
            by_child[joint.child] = joint
        return cls(
            model_name=str(data["model_name"]),
            root_frame=str(data.get("root_frame", "base_link")),
            arm_base_frame=str(data.get("arm_base_frame", "arm_base_link")),
            total_motors=int(layout["total_motors"]),
            head_yaw_index=int(layout["head_yaw_index"]),
            head_pitch_index=int(layout["head_pitch_index"]),
            left_arm_indices=tuple(int(i) for i in layout["left_arm_indices"]),
            right_arm_indices=tuple(int(i) for i in layout["right_arm_indices"]),
            joints_by_child=by_child,
        )

    @classmethod
    def from_profile(cls, profile: RobotProfile) -> KinematicChain:
        return cls.from_dict(profile.load_kinematic_chain_data())

    def forward_transform(
        self,
        child_frame: str,
        motor_angles_rad: Sequence[float],
        *,
        parent_frame: str | None = None,
    ) -> np.ndarray:
        """Compute ``parent_T_child`` along the kinematic tree for ``motor_angles_rad``."""
        q = require_finite_array(motor_angles_rad, (self.total_motors,))
        target_parent = self.root_frame if parent_frame is None else parent_frame
        result = np.eye(4, dtype=float)
        frame = child_frame
        visited: set[str] = set()
        while frame != target_parent:
            if frame in visited:
                raise ValueError(f"Cycle detected in kinematic chain at {frame!r}")
            visited.add(frame)
            if frame not in self.joints_by_child:
                raise ValueError(
                    f"Cannot trace kinematic chain from {child_frame!r} to {target_parent!r}; "
                    f"stopped at {frame!r}"
                )
            joint = self.joints_by_child[frame]
            rot = Rotation.from_euler("xyz", joint.rpy)
            if joint.axis is not None:
                if joint.motor_index is None:
                    raise ValueError(
                        f"Actuated joint {joint.name!r} has no motor_index in kinematic chain"
                    )
                angle = float(q[joint.motor_index])
                rot = rot * Rotation.from_rotvec(np.asarray(joint.axis, dtype=float) * angle)
            result = make_transform(rot.as_matrix(), joint.xyz) @ result
            frame = joint.parent
        return result


def arm_base_in_base(
    motor_angles_rad: Sequence[float],
    chain: KinematicChain,
) -> np.ndarray:
    """Compute ``base_T_arm_base`` via torso forward kinematics."""
    return chain.forward_transform(
        chain.arm_base_frame,
        motor_angles_rad,
        parent_frame=chain.root_frame,
    )


def head_camera_in_base(
    motor_angles_rad: Sequence[float],
    chain: KinematicChain,
    head_extrinsics: Mapping[str, Any],
) -> np.ndarray:
    """Compute ``base_T_head_camera`` from calibrated head extrinsics and neck yaw/pitch."""
    q = require_finite_array(motor_angles_rad, (chain.total_motors,))
    T = make_transform(head_extrinsics["rotation"], head_extrinsics["shift"])
    yaw_pitch = (float(q[chain.head_yaw_index]), float(q[chain.head_pitch_index]))
    for key, angle in zip(("yaw", "pitch"), yaw_pitch):
        axis = require_finite_array(head_extrinsics["axes_base"][key], (3,))
        point = require_finite_array(head_extrinsics["axis_points_base"][key], (3,))
        ref_angle = float(head_extrinsics["reference_angles"][key])
        R_mat = Rotation.from_rotvec(axis * (angle - ref_angle)).as_matrix()
        T = make_transform(R_mat, point - R_mat @ point) @ T
    return arm_base_in_base(q, chain) @ T


def wrist_camera_in_base(
    ee_pose7_in_base: Sequence[float],
    hand_extrinsics: Mapping[str, Any],
) -> np.ndarray:
    """Compute ``base_T_wrist_camera`` from measured ``base_T_ee`` and calibrated ``cam_to_ee``."""
    return pose_to_matrix(ee_pose7_in_base) @ make_transform(
        hand_extrinsics["rotation"],
        hand_extrinsics["shift"],
    )
