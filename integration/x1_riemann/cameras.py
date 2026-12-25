"""Static-scene geometry for the rectified left views from robot-311-hq."""
import json
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from frames import table_to_base

HERE = Path(__file__).resolve().parent
CAL = json.loads((HERE / 'camera311.json').read_text())
MODEL = json.loads((HERE.parent / 'x1_skydive/static/model.json').read_text())
CHAIN = {j['child']: j for j in MODEL['joints']}
WORLD_FROM_BASE = np.linalg.inv(table_to_base([0, 0, 0]))


def transform(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def from_pose(pose):
    return transform(Rotation.from_quat(pose[3:]).as_matrix(), pose[:3])


def base_arm(q):
    result = np.eye(4)
    frame = 'arm_base_link'
    while frame != 'base_link':
        j = CHAIN[frame]
        r = Rotation.from_euler('xyz', j['rpy'])
        if j['axis']:
            angle = q[15 + int(j['name'][-1])]
            r = r * Rotation.from_rotvec(np.array(j['axis']) * angle)
        result = transform(r.as_matrix(), j['xyz']) @ result
        frame = j['parent']
    return result


def head_pose(q):
    h = CAL['extrinsics']['head']
    T = transform(h['rotation'], h['shift'])
    for key, angle in zip(('yaw', 'pitch'), q[16:18]):
        axis = np.array(h['axes_base'][key])
        p = np.array(h['axis_points_base'][key])
        R = Rotation.from_rotvec(axis * (angle - h['reference_angles'][key])).as_matrix()
        T = transform(R, p - R @ p) @ T
    return base_arm(q) @ T


@dataclass
class Camera:
    K: np.ndarray
    world_T_camera: np.ndarray
    size: tuple

    def ray(self, pixel):
        T = self.world_T_camera
        v = T[:3, :3] @ np.linalg.solve(self.K, [*pixel, 1.])
        return T[:3, 3], v / np.linalg.norm(v)

    def project(self, xyz):
        T = self.world_T_camera
        p = self.K @ T[:3, :3].T @ (np.asarray(xyz) - T[:3, 3])
        if p[2] <= 0:
            return None
        return tuple((p[:2] / p[2]).tolist())


def cameras(images, obs, head_depth=None):
    result = {}
    for name, image in images.items():
        if name == 'head':
            T = head_pose(obs['joints'])
        else:
            arm = name.split('_')[0]
            e = CAL['extrinsics'][arm + '_hand']
            T = from_pose(obs['arms'][arm]['base_T_ee_xyz_m_xyzw']) @ transform(e['rotation'], e['shift'])
        if name == 'head' and head_depth is not None:
            # Match the depth lookup's pixel-centre convention for back-projection.
            k = dict(zip(('fx', 'fy', 'cx', 'cy'), head_depth['intrinsics']))
            source_wh = head_depth['mm'].shape[::-1]
        else:
            k = CAL['intrinsics'][name]
            source_wh = CAL['source_wh']
        sx, sy = np.array(image.size) / source_wh
        K = np.array([[sx*k['fx'], 0, sx*(k['cx']+.5)-.5],
                      [0, sy*k['fy'], sy*(k['cy']+.5)-.5], [0, 0, 1]])
        result[name] = Camera(K, WORLD_FROM_BASE @ T, image.size)
    return result


@dataclass
class Spot:
    xyz: tuple
    gap_mm: float | None
    def __iter__(self):
        return iter(self.xyz)


def locate(cam, uv, *, z=None, pair=None):
    """Plane intersection or midpoint of the shortest segment joining two rays."""
    origin, ray = cam.ray(uv)
    if (z is None) == (pair is None):
        raise ValueError("Use either z or pair")
    if pair is None:
        if ray[2] == 0 or (z - origin[2])/ray[2] <= 0:
            raise ValueError("Plane not visible along ray")
        return Spot(tuple((origin + ray * ((z - origin[2])/ray[2])).tolist()), None)
    other, v = pair[0].ray(pair[1])
    ts, _, rank, _ = np.linalg.lstsq(np.column_stack([ray, -v]), other-origin, rcond=None)
    if rank < 2 or min(ts) <= 0:
        raise ValueError("No finite point in front of both cameras")
    a, b = origin + ray*ts[0], other + v*ts[1]
    return Spot(tuple(((a+b)/2).tolist()), float(np.linalg.norm(a-b)*1000))
