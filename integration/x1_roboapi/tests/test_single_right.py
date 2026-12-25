import json
from pathlib import Path
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import x1_roboapi_single as single
from x1_roboapi_single.returns import native_targets
from geometry import FrameMap


class RightPluginTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((Path(__file__).resolve().parents[1]/'config.json').read_text())
        self.mapping=FrameMap(self.config['arms']['right'])
        self.poses=np.array([[.3,-.3,1.2,1,0,0,0],[.301,-.3,1.2,1,0,0,0],[.302,-.3,1.2,1,0,0,0]])
        self.permit={'purpose':'single-right-calibration-return','arm_id':1,'expires_at':time.time()+60,
                     'destination_flange_wxyz':self.poses[-1].tolist(),'ee_box_base_m':[[-2,2],[-2,2],[0,2]]}

    def test_sdk_wxyz_flange_roundtrip_uses_right_geometry(self):
        q=Rotation.from_euler('xyz',[.1,.4,-.2]).as_quat();ee=np.r_[[.5,-.3,1.1],q].tolist()
        h=single.Hub.__new__(single.Hub)
        h.backend=SimpleNamespace(frame_maps={'right':self.mapping})
        pose=h.pose({'robot_info':{'arms':[{}, {'ee_xquat_in_base':ee}]}})
        permit=dict(self.permit,destination_flange_wxyz=pose.tolist())
        recovered=native_targets([pose,pose],self.mapping,permit)
        np.testing.assert_allclose(recovered[-1,:3],ee[:3],atol=1e-9)
        self.assertAlmostEqual(abs(recovered[-1,3:]@np.array(ee[3:])),1)

    def test_return_rejects_left_or_unreviewed_destination(self):
        native_targets(self.poses,self.mapping,self.permit)
        for update in [{'arm_id':0},{'expires_at':0},{'purpose':'policy'}, {'destination_flange_wxyz':[0,0,0,1,0,0,0]}]:
            with self.assertRaises(ValueError):native_targets(self.poses,self.mapping,dict(self.permit,**update))

    def test_return_rejects_outside_corridor_discontinuity_and_rotation(self):
        with self.assertRaises(ValueError):native_targets(self.poses,self.mapping,dict(self.permit,ee_box_base_m=[[0,.01],[0,.01],[0,.01]]))
        changed=self.poses.copy();changed[1,0]+=.1
        with self.assertRaises(ValueError):native_targets(changed,self.mapping,self.permit)
        changed=self.poses.copy();changed[1,3:]=[0,1,0,0]
        with self.assertRaises(ValueError):native_targets(changed,self.mapping,self.permit)

    def test_regular_control_cannot_start(self):
        with patch.object(single,'hub',return_value=object()):arm=single.RightArm(single.RightArmConfig(),None)
        with self.assertRaisesRegex(RuntimeError,'不开放策略'):arm.connect()
        self.assertFalse(arm.live)
        with self.assertRaises(RuntimeError):arm.servo_pose(self.poses[0],position_only=True)

    def test_camera_identity_and_staleness_are_checked(self):
        import threading
        b=SimpleNamespace(lock=threading.Lock(),images={})
        with patch.object(single,'hub',return_value=SimpleNamespace(backend=b)):camera=single.RightCamera(single.RightCameraConfig())
        f={'pair_id':0,'camera_id':1,'source_age_s':0.05}
        b.images['right']=(f,time.monotonic());camera._frame()
        b.images['right']=(dict(f,camera_id=3),time.monotonic())
        with self.assertRaisesRegex(RuntimeError,'identity'):camera._frame()
        b.images['right']=(f,time.monotonic()-2)
        with self.assertRaisesRegex(RuntimeError,'stale'):camera._frame()

    def test_plugin_identity_is_right_only(self):
        from roboapi.hardware.registry import component_plugin
        for kind in ['arm','camera','gripper']:
            p=component_plugin(kind,'x1_right')
            self.assertEqual(len(p.options),1)
        self.assertIn('/right/',single.RightArmConfig().connection_id)

if __name__=='__main__':unittest.main()
