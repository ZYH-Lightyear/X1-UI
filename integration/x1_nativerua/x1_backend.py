"""X1 hardware binding for the upstream Native-RUA bimanual runtime."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]/'work/native-rua/upstream/src'), str(HERE.parent/'x1_riemann')]
from nativerua.adapters.tianji_robot.host_runtime import BimanualHostRuntime, RawObservation
from nativerua.adapters.tianji_robot.schema import ArmSnapshot, CameraCalibration, ReceiptStatus
from nativerua.adapters.tianji_robot.run_agent import CommandGate, QwenVLLMClient, run_episode
from cameras import CAL, WORLD_FROM_BASE, cameras as camera_poses, transform
from frames import grasp_goal
from observe import observe
from robot import ARMS, EE_GRASP, X1Robot, move_request


def arm_states(obs):
    arms = {}
    for i, side in enumerate(ARMS):
        a = obs['arms'][side]
        pose = a['base_T_ee_xyz_m_xyzw']
        rpy = Rotation.from_quat(pose[3:]).as_euler('xyz', degrees=True)
        arms[side] = ArmSnapshot(
            arm=side, joints_deg=tuple(np.degrees(obs['joints'][8*i:8*i+7]).tolist()),
            tcp_xyz=tuple(pose[:3]), tcp_rpy_deg=tuple(rpy.tolist()), holding=bool(a['grasped']),
            # Upstream normalized-opening fallback, not a measured X1 jaw width.
            gripper_width_m=0.08*a['opening'])
    return arms


class X1Backend(X1Robot):
    def refresh(self, sample=None):
        # X1 Control exposes the three rectified RGB views and KSystem feedback.
        self.images, self.obs = observe() if sample is None else sample[:2]
        self.cams = camera_poses(self.images, self.obs)

    def capture_raw(self, cameras=None):
        if not self.replay:
            self.refresh()
        now = time.time()
        rev = CAL['machine_id'] + '/' + CAL['extrinsics']['updated_at']
        rgb, calibs, stamps = {}, {}, {}
        for name in self.images if cameras is None else cameras:
            cam = self.cams[name]
            rgb[name] = np.asarray(self.images[name]).copy()
            stamps[name] = now - (self.obs['image_age_s'][name] or 0.)
            # Keep TCPs, cameras and action targets in X1 base_link throughout.
            T = np.linalg.inv(WORLD_FROM_BASE) @ cam.world_T_camera
            calibs[name] = CameraCalibration(
                camera_id=name, width=cam.size[0], height=cam.size[1],
                K=tuple(map(tuple, cam.K.tolist())), dist_coeffs=(),
                T_base_cam=tuple(map(tuple, T.tolist())), calib_rev=rev, captured_at_s=stamps[name])
        return RawObservation(rev, now, rgb, calibs, stamps, arm_states(self.obs))

    def execute_command(self, cmd, target_xyz):
        side = cmd.arm
        if cmd.contact_expected:
            return ReceiptStatus.REJECTED, 'KSystem has no Tianji torque-probe equivalent', {}, None

        def packet(state, base, q):
            if cmd.action == 'home':
                return {'GoHomeReq': dict(arm_id=ARMS.index(side), mode=None,
                                          motion_planning=None, execution_policy='replace')}
            if cmd.rpy_deg is None:
                goal = grasp_goal(WORLD_FROM_BASE[:3,:3] @ xyz, *state.angles)
            else:
                rot = Rotation.from_euler('xyz', cmd.rpy_deg, degrees=True).as_matrix()
                goal = WORLD_FROM_BASE @ transform(rot, xyz) @ EE_GRASP
            return move_request(side, goal, base, q)

        offsets = cmd.waypoints_offsets if cmd.action == 'move_path' else [(0,0,0)]
        for offset in offsets:
            if cmd.action == 'gripper':
                reply = self.gripper(side, cmd.gripper_opening, dry_run=cmd.dry_run)
            else:
                if cmd.action != 'home':
                    xyz = np.asarray(target_xyz) + offset
                reply = self._send(side, packet, cmd.dry_run)
            if hasattr(reply, 'rejected'):
                return ReceiptStatus.REJECTED, reply.rejected, {}, None
            if not hasattr(reply, 'receipt'):
                reason = 'KSystem IK dry-run unavailable' if cmd.dry_run else 'read-only observation'
                return ReceiptStatus.REJECTED, reason, {'request': reply.request}, None
            result = reply.receipt['result']
            for resource in result.get('resources', []):
                if resource.get('stopped_by_force') or resource.get('current_limit_reached') or resource.get('contact_detected'):
                    return ReceiptStatus.PROTECTIVE_STOP, resource.get('terminal_reason'), result, arm_states(self.obs)
            if not reply.ok:
                status = ReceiptStatus.REJECTED if reply.executed is False else ReceiptStatus.OUTCOME_UNKNOWN
                return status, result.get('code') or result.get('stage'), result, arm_states(self.obs)
        return ReceiptStatus.COMPLETED, 'ok', result, arm_states(self.obs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task')
    parser.add_argument('--live', action='store_true', help='Send commands to the physical X1')
    args = parser.parse_args()
    client = QwenVLLMClient('http://127.0.0.1:18381/v1', 'NativeRUA-9B-RoboDojo')
    with X1Backend(live=args.live) as backend:
        runtime = BimanualHostRuntime(backend, gate=CommandGate(max_stale_versions=2))
        trace = run_episode(runtime, client, args.task)
        print(trace.finish_payload)
