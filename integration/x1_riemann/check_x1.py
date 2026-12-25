"""Compare preview packets to X1 Control using a single read-only KSystem sample."""
import json
import sys
import numpy as np

from robot import ROOT, ARMS, X1Robot
from cameras import CAL, base_arm, from_pose
from observe import observe

for sub in ('x1_skydive', 'x1_roboapi', 'x1_pear/vendor'):
    sys.path.insert(0, str(ROOT/sub))
from direct import credentials
from native import Native
from step import make_request


def main():
    images, obs = observe()
    cfg = json.loads((ROOT/'x1_skydive/config.json').read_text())
    host, token = credentials(cfg)
    client = Native(host=host, token=token)
    try:
        assert client.hello['info']['machine_id'] == CAL['machine_id']
        info = client.request('get_robot_info')
    finally:
        client.close()

    obs['joints'] = info['motor_angles_rad']
    for name, arm in zip(ARMS, info['arms']):
        obs['arms'][name].update(base_T_ee_xyz_m_xyzw=arm['ee_xquat_in_base'],
                               opening=arm['gripper_angle']/100, grasped=arm['grasped'])
    robot = X1Robot(sample=(images, obs))
    np.testing.assert_allclose(base_arm(obs['joints']), from_pose(info['arm_base_xquat_in_base']), atol=1e-9)
    for arm in ARMS:
        for axis, offset in zip("xyz", [(0,.01,0),(-.01,0,0),(0,0,.01)]):
            pkt = robot.goto(arm, by=offset, dry_run=True).request['XquatMoveReq']
            ref = make_request(dict(arm=arm, frame='world', axis=axis, amount=10),info)['XquatMoveReq']
            assert pkt.pop('linear_velocity_mps') == .25
            assert pkt.pop('angular_velocity_rad_s') == .785
            np.testing.assert_allclose(pkt.pop('target_xyz'), ref.pop('target_xyz'), atol=1e-9)
            np.testing.assert_allclose(abs(np.dot(pkt.pop('target_quat'),ref.pop('target_quat'))),1.,atol=1e-9)
            assert pkt == ref
        for label, sign in [('open',1),('close',-1)]:
            ref = make_request(dict(arm=arm, frame='world', axis='grip', amount=sign), info)
            assert robot.gripper(arm,label).request == ref
    print('Verified 6 half-speed translation and 4 unmodified gripper packets. No dispatch.')


if __name__ == '__main__':
    main()
