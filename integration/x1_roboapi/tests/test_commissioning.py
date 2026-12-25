import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from commissioning import validate_probe,check_native_stops
from pose_frames import relative_pose
from geometry import matrix_from_pose7,pose7

class ProbeTest(unittest.TestCase):
 def test_open_gripper_current_stop_requires_visual_review(self):
  r={'resources':[{'resource':'right_gripper','current_limit_reached':True,'target_reached':False}]}
  self.assertTrue(check_native_stops({'SetGripperReq':{'angle':100}},r))
  self.assertFalse(r['resources'][0]['target_reached'])
 def test_arm_stops_remain_blocked(self):
  for flag in ['current_limit_reached','contact_detected','stopped_by_force']:
   with self.assertRaises(RuntimeError):check_native_stops({'FollowXquatTrajectoryReq':{}},{'resources':[{'resource':'right_arm',flag:True}]})
 def test_gripper_contact_requires_visual_review(self):
  self.assertTrue(check_native_stops({'SetGripperReq':{'angle':0}},{'resources':[{'resource':'left_gripper','contact_detected':True,'target_reached':False}]}))
 def test_gripper_force_stop_remains_blocked(self):
  with self.assertRaises(RuntimeError):check_native_stops({'SetGripperReq':{'angle':100}},{'resources':[{'resource':'right_gripper','stopped_by_force':True}]})
 def test_measured_arm_base_conversion(self):
  parent=[-.04,0,1.09,0,.27,0,(1-.27**2)**.5]
  goal=[.43,-.38,1.20,0,2**-.5,0,2**-.5]
  expected=pose7(np.linalg.inv(matrix_from_pose7(parent))@matrix_from_pose7(goal))
  np.testing.assert_allclose(relative_pose(parent,goal),expected,atol=1e-12)
 def test_relative_pose_preserves_probe(self):
  parent=[-.04,0,1.09,0,.27,0,(1-.27**2)**.5]
  start=[.43,-.38,1.20,0,2**-.5,0,2**-.5];end=start.copy();end[1]+=.02
  local_start=relative_pose(parent,start);local_end=relative_pose(parent,end)
  np.testing.assert_allclose(np.array(local_end[:3])-local_start[:3],[0,.02,0],atol=1e-12)
 def sample(self):
  a=np.tile([0,0,1,1,0,0,0,1,0],(61,1)).astype(float)
  b={s+'_arm':a.copy() for s in ('left','right')}
  b.update({s+'_gripper':np.full((61,1),.3) for s in ('left','right')})
  b['right_arm'][:,2]+=np.linspace(0,.02,61)
  return b,{'side':'right','stage':'probe','axis':'z'}
 def test_probe(self):
  b,p=self.sample();self.assertEqual(validate_probe(b,p)[0],61)
 def test_five_cm_requires_matching_permit(self):
  b,p=self.sample();b['right_arm'][:,2]=1+np.linspace(0,.05,61)
  with self.assertRaises(ValueError):validate_probe(b,p)
  p['distance_cm']=5
  self.assertEqual(validate_probe(b,p)[0],61)
  b['right_arm'][-1,2]=1.06
  with self.assertRaises(ValueError):validate_probe(b,p)
 def test_large_probe(self):
  b,p=self.sample();b['right_arm'][:,2]+=np.linspace(0,.01,61)
  with self.assertRaises(ValueError):validate_probe(b,p)
 def test_direction_answer_is_owned_by_official_wizard(self):
  b,p=self.sample();p['axis']='x'
  self.assertEqual(validate_probe(b,p)[0],61)
 def test_other_arm(self):
  b,p=self.sample();b['left_arm'][-1,0]+=.01
  with self.assertRaises(ValueError):validate_probe(b,p)
 def test_rotation(self):
  b,p=self.sample();b['right_arm'][-1,3:]=[0,1,0,-1,0,0]
  with self.assertRaises(ValueError):validate_probe(b,p)
 def test_nonfinite(self):
  b,p=self.sample();b['right_arm'][4,0]=np.nan
  with self.assertRaises(ValueError):validate_probe(b,p)
 def test_gripper(self):
  b,p=self.sample();b['right_arm'][:,2]=1;p.update(stage='gripper',opening=0)
  b['right_gripper'][:,0]=np.linspace(.3,0,61)
  self.assertEqual(validate_probe(b,p)[0],61)
 def test_gripper_during_translation(self):
  b,p=self.sample();b['right_gripper'][-1]=1
  with self.assertRaises(ValueError):validate_probe(b,p)

if __name__=='__main__':unittest.main()
