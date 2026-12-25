"""Pure geometry only. T_A_B maps coordinates from B into A. Distances in metres."""
import numpy as np
from scipy.spatial.transform import Rotation

# Virtual table axes right, forward, up. Assumes an aligned, level table.
BASE_R_TABLE = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])


def table_to_base(origin_in_base):
    """Supply a measured origin, e.g. the midpoint of the near desk edge."""
    T = np.eye(4)
    T[:3, :3] = BASE_R_TABLE
    T[:3, 3] = origin_in_base
    return T


def grasp_goal(xyz, pitch, yaw, roll):
    """Riemann's grasp frame. +X points along the fingers. +Y is the closing axis."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("ZYX", [90 + yaw, pitch, roll], degrees=True).as_matrix()
    T[:3, 3] = xyz
    return T


def arm_base_goal(table_T_grasp, base_T_table, base_T_arm_base, ee_T_grasp):
    """Supply the calibrated, arm-specific EE-to-grasp transform, including axis alignment."""
    T = np.linalg.inv(base_T_arm_base) @ base_T_table @ table_T_grasp @ np.linalg.inv(ee_T_grasp)
    return T[:3, 3].tolist(), Rotation.from_matrix(T[:3, :3]).as_quat().tolist()
