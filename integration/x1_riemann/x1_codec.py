"""Wire format and sensor conversion shared by hardware and simulation. No transport."""

from types import SimpleNamespace as NS
import io
from PIL import Image
from scipy.spatial.transform import Rotation
from cameras import WORLD_FROM_BASE, from_pose, transform
from frames import arm_base_goal

ARMS = ("left", "right")
# Half of robot-311-hq's Compliant Cartesian interpolation settings.
LINEAR_MPS = 0.5 * 0.5
ANGULAR_RAD_S = 1.57 * 0.5
# V3 URDF: EE +Z points along the fingers and +Y spans the jaw. Nominal TCP.
EE_GRASP = transform([[0, 0, -1], [0, 1, 0], [1, 0, 0]], [0, 0, 0])


def read_arm(pose, opening, grasped):
    T = WORLD_FROM_BASE @ from_pose(pose) @ EE_GRASP
    heading, pitch, roll = Rotation.from_matrix(T[:3, :3]).as_euler("ZYX", degrees=True)
    return NS(
        at=tuple(T[:3, 3].tolist()),
        angles=(float(pitch), float((heading + 90) % 360 - 180), float(roll)),
        gripper=opening,
        opening=opening,
        holding=grasped,
        width_m=None,
    )


def move_request(arm, goal, arm_base, qpos):
    xyz, quat = arm_base_goal(goal, WORLD_FROM_BASE.T, arm_base, EE_GRASP)
    return {
        "XquatMoveReq": dict(
            arm_id=ARMS.index(arm),
            target_xyz=xyz,
            target_quat=quat,
            position_frame="arm_base_link",
            orientation_frame="arm_base_link",
            ik_domain="arm_only",
            linear_velocity_mps=LINEAR_MPS,
            angular_velocity_rad_s=ANGULAR_RAD_S,
            motion_planning=True,
            interpolation="linear",
            execution_policy="enqueue",
            completion_policy="settled",
            gpos=[],
            rotation_weights=[],
            force_threshold=[],
            q_ref=list(qpos),
            locked_joints=[],
        )
    }


def head_image(packet):
    with Image.open(io.BytesIO(packet["jpg"].tobytes())) as image:
        return image.convert("RGB").resize((448, 252))
