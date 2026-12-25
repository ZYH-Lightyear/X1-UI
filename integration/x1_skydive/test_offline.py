"""Offline only. No SSH, no HTTP, no actual controller."""
import json, sys, time, unittest
from unittest.mock import Mock, patch
import jsonschema
import numpy as np
from scipy.spatial.transform import Rotation as R
import server
import transport
from step import make_request

SAMPLE=json.loads((server.SAMPLE/'samples.json').read_text())[0]['info']
SCHEMA=json.loads((server.ROOT/'work/ksystem-protocol-schema.txt').read_text())['methods']['execute_manipulation']['params']
VALIDATE=jsonschema.validators.validator_for(SCHEMA)(SCHEMA).validate

class TestSkydive(unittest.TestCase):
    def test_native_geometry(self):
        parent=SAMPLE['arm_base_xquat_in_base']
        base=R.from_quat(parent[3:])
        for side,i in [('left',0),('right',1)]:
            ee=SAMPLE['arms'][i]['ee_xquat_in_base']
            for j,axis in enumerate(('x','y','z','roll','pitch','yaw','grip')):
                for frame,sign in [('world',1),('world',-1),('local',1),('local',-1)]:
                    amount=sign*(40 if j<3 else 5 if j<6 else 1)
                    result=make_request(dict(arm=side,axis=axis,amount=amount,frame=frame),SAMPLE)
                    VALIDATE(result)
                    if axis=='grip':
                        self.assertEqual(result['SetGripperReq']['angle'],100 if sign>0 else 0)
                        self.assertEqual(result['SetGripperReq']['arm_id'],i)
                        continue
                    params=result['XquatMoveReq']
                    self.assertEqual(params['arm_id'],i)
                    self.assertEqual(params['ik_domain'],'arm_only')
                    delta=base.apply(params['target_xyz'])+parent[:3]-ee[:3]
                    expected=np.eye(3)[j%3]*sign
                    if frame=='local':expected=R.from_quat(ee[3:]).apply(expected)
                    np.testing.assert_allclose(delta,expected*(.04 if j<3 else 0),atol=1e-9)
                    rot=base*R.from_quat(params['target_quat'])*R.from_quat(ee[3:]).inv()
                    np.testing.assert_allclose(rot.as_rotvec(degrees=True),expected*(5 if j>=3 else 0),atol=1e-8)

    def test_worker_receipts(self):
        # Exercise the real client / worker pipe with a fake native controller.
        fake="""import sys,types,json
n=types.ModuleType("native")
class Fake:
    boot='a'
    def request(self,method,*args,**kw):
        if method=='get_status':return {}
        if method=='get_robot_info':return INFO
        assert method=='execute_manipulation' and args[0]['XquatMoveReq']['arm_id']==0
        kw['emit']({'event':'accepted','action_id':'42'})
        return dict(action_id='42',result={'status':0,'code':'none','terminal_reason':'target_reached','resources':[]},server_boot_id='a')
    def close(self):pass
n.Native=Fake
n.DispatchRejected=RuntimeError
n.check_idle=lambda *a:None
sys.modules['native']=n
"""
        source=fake+'\nINFO='+repr(SAMPLE)+'\n'+(server.HERE/'step.py').read_text()
        channel=transport.RPCStream({},'action',argv=[sys.executable,'-B','-u','-c',
             'import sys;sys.path.insert(0,'+repr(str(server.BRIDGE))+')\n'+source])
        try:
            robot=server.Robot()
            robot.connected=True
            robot.session="local"
            robot.boot="a"
            robot.action=channel
            robot.stop=Mock(healthy=True)
            robot.read=Mock(return_value={'ready':True})
            step=dict(arm='left',axis='x',amount=1,frame='world')
            res=robot.step('local',step)
            self.assertEqual(res['id'],'42')
            self.assertTrue(res['ok'])
            self.assertEqual(channel.requests_sent,1)
            self.assertIsNone(robot.active)
            robot.stop.request.assert_not_called()
            with self.assertRaises(transport.NotExecuted):
                channel.request('step',step,write=True,expected_boot='a',before_dispatch=lambda:False)
        finally:channel.close()

    def test_shared_camera_streams(self):
        robot=server.Robot()
        robot.connected=True
        robot.session='local'
        robot.read=Mock(return_value={'age':0.1})
        robot.cameras=server.Cameras(server.CONFIG)
        with patch.object(robot.cameras,'stream') as stream, patch('direct.threading.Thread') as thread:
            robot.video('local')
            robot.cameras.update(dict(name='ego',image='frame',source_age_s=.1))
            view=robot.monitor()
            self.assertEqual(view['frames'],{'ego':'frame'})
            self.assertGreaterEqual(view['ages']['ego'],.1)
            self.assertEqual([c.kwargs['args'] for c in thread.call_args_list],[('head',),('hands',)])
            self.assertTrue(all(c.kwargs['target']==stream for c in thread.call_args_list))
            with self.assertRaises(ValueError):robot.video('wrong')
        robot.close()
        with self.assertRaises(ValueError):robot.monitor()

    def test_stop_is_scoped(self):
        r=server.Robot()
        r.connected=True
        r.session='local'
        r.stop=Mock()
        r.cancel('local')
        r.stop.request.assert_not_called()
        r.active={'arm':1,'id':'42'}
        r.cancel('local')
        r.cancel('local')
        r.stop.request.assert_called_once()
        self.assertEqual(r.stop.request.call_args.args[1]['arm_id'],1)
        with self.assertRaises(ValueError):r.cancel('wrong')
if __name__=='__main__':unittest.main()
