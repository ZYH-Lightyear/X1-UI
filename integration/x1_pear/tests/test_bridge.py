import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import io
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import x1

spec=importlib.util.spec_from_file_location('remote_worker',ROOT/'remote.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
spec=importlib.util.spec_from_file_location('wire',ROOT/'vendor/wire.py')
wire=importlib.util.module_from_spec(spec);spec.loader.exec_module(wire)
worker.mp_pack,worker.mp_unpack=wire.mp_pack,wire.mp_unpack


def zero():
    return {p:dict.fromkeys(x1.ARM_KEYS if p.endswith('_arm') else ('width',),0) for p in x1.PARTS}


class Tests(unittest.TestCase):
    def setUp(self):
        self.cfg=x1.load_config(ROOT/'config.example.json')
        self.obs={'server_boot_id':'boot','robot_info':{'arms':[
            {'ee_xquat_in_base':[.3,.2,1.,0,0,0,1]}, {'ee_xquat_in_base':[.3,-.2,1.,0,0,0,1]}]}}

    def test_no_change_generates_no_command(self):
        self.assertEqual(x1.plan(zero(),self.obs,self.cfg)['commands'],[])

    def test_cm_and_base_frame(self):
        a=zero();a['left_arm']['z']=2
        p=x1.plan(a,self.obs,self.cfg)['commands'][0]['XquatMoveReq']
        self.assertEqual(p['target_xyz'],[.3,.2,1.02]);self.assertEqual(p['ik_domain'],'auto')
        self.assertEqual(p['position_frame'],'base_link');self.assertEqual(p['execution_policy'],'enqueue')

    def test_dual_is_atomic(self):
        a=zero();a['left_arm']['x']=1;a['right_arm']['y']=1
        c=x1.plan(a,self.obs,self.cfg)['commands']
        self.assertEqual(len(c),1);self.assertIn('DualXquatMoveReq',c[0])

    def test_rpy_roundtrip(self):
        for angles in ([.4,.5,-.3],[-1.,.6,2.]):
            self.assertTrue(all(abs(a-b)<1e-9 for a,b in zip(angles,x1.rpy(x1.quat(angles)))))

    def test_bounds(self):
        a=zero();a['left_arm']['x']=4;a['left_arm']['y']=4
        with self.assertRaises(ValueError):x1.plan(a,self.obs,self.cfg)
        a=zero();a['left_arm']['z']=1;self.cfg['workspace_base_m']=[[0,.5],[-.5,.5],[0,.9]]
        with self.assertRaises(ValueError):x1.plan(a,self.obs,self.cfg)

    def test_gripper_missing_calibration_rejects_whole_plan(self):
        a=zero();a['left_arm']['z']=1;a['right_gripper']['width']=-1
        with self.assertRaises(ValueError):x1.plan(a,self.obs,self.cfg)

    def test_gripper_order_and_sign(self):
        self.cfg['grippers']['0']={'open_native':80,'close_native':2,'max_current':.5}
        a=zero();a['left_arm']['z']=1;a['left_gripper']['width']=-100
        c=x1.plan(a,self.obs,self.cfg)['commands']
        self.assertIn('XquatMoveReq',c[0]);self.assertEqual(c[1]['SetGripperReq']['angle'],2)

    def test_bad_outputs(self):
        for bad in (float('nan'),float('inf'),True,'1'):
            a=zero();a['left_arm']['x']=bad
            with self.assertRaises(ValueError):x1.validate_action(a)
        with self.assertRaises(ValueError):x1.parse_action('{"x":1,"x":2}')
        with self.assertRaises(ValueError):x1.parse_action('```json\n'+json.dumps(zero())+'\n``` extra')
        self.assertEqual(x1.parse_action('```json\n'+json.dumps(zero())+'\n```'),zero())

    def test_messagepack_binary_and_nonfinite(self):
        v={'data':b'\x00\x01','request_seq':'18446744073709551615','a':[None,True,-1,.1]}
        self.assertEqual(wire.mp_unpack(wire.mp_pack(v)),v)
        with self.assertRaises(ValueError):wire.mp_pack(float('nan'))

    def fake_native(self,frames):
        class Fake:
            def __init__(self):self.sent=[]
            def send_binary(self,b):self.sent.append(wire.mp_unpack(b))
            def recv(self):return wire.mp_pack(frames.pop(0))
        n=object.__new__(worker.Native);n.boot='boot';n.seq=0;n.w=Fake();return n

    def test_command_acceptance_is_not_completion(self):
        frames=[{'type':'accepted','server_boot_id':'boot','request_seq':'1','action_id':'12'},
                {'type':'result','server_boot_id':'boot','request_seq':'1','action_id':'12','result':{'status':0}}]
        n=self.fake_native(frames);r=n.request('execute_manipulation',{},write=True)
        self.assertEqual(r['result']['status'],0);self.assertEqual(len(frames),0)

    def test_uncorrelated_and_restart_never_replay(self):
        for frames in ([{'type':'response','server_boot_id':'other','request_seq':'1','result':{}}],
                       [{'type':'result','server_boot_id':'boot','request_seq':'1','action_id':'9','result':{'status':0}}]):
            n=self.fake_native(frames)
            with self.assertRaises(RuntimeError):n.request('execute_manipulation',{},write=True)
            self.assertEqual(len([x for x in n.w.sent if x['type']=='call']),1)

    def test_health_requires_motor_validity(self):
        obs={'status':{'controller_available':True,'actions':[]},'robot_info':{
            'sensor_stale':False,'controller_running':False,'stability_status':'stable','motor_angles_valid':[]}}
        with self.assertRaises(RuntimeError):worker.healthy(obs)

    def test_request_schema(self):
        # Required fields from the robot's actual protocol snapshot, including dual arm fields.
        s=json.loads((ROOT/'../../work/ksystem-protocol-schema.txt').resolve().read_text())
        defs=s['methods']['execute_manipulation']['params']['$defs']
        for both in (False,True):
            a=zero();a['left_arm']['z']=1
            if both:a['right_arm']['z']=1
            command=x1.plan(a,self.obs,self.cfg)['commands'][0];name=next(iter(command))
            definition=defs['manipulation__wire_detail__'+name+'Fields']
            self.assertTrue(set(definition['required'])<=set(command[name]))

    def test_openai_image_request_and_result(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);obs=copy.deepcopy(self.obs);obs['capture_window_s']=1
            for arm in obs['robot_info']['arms']:arm['gripper_angle']=1
            x1.dump(folder/'observation.json',obs)
            for side in ('head','left','right'):
                (folder/side).mkdir();(folder/side/'rgb.jpg').write_bytes(b'JPEG-fixture')
            reply={'status':'completed','output':[{'type':'message','content':[
                {'type':'output_text','text':json.dumps(zero())}]}],'usage':{'total_tokens':1}}
            def fake(req,timeout):
                body=json.loads(req.data)
                self.assertEqual(body['model'],'gpt-6-astra')
                self.assertEqual(len([c for c in body['input'][0]['content'] if c['type']=='input_image']),3)
                self.assertFalse(body['store']);self.assertNotIn('token',body)
                return io.BytesIO(json.dumps(reply).encode())
            with patch.dict(x1.os.environ,{'OPENAI_API_KEY':'fake-test-key','OPENAI_MODEL':'gpt-6-astra'}),patch.object(x1.urllib.request,'urlopen',fake):
                self.assertEqual(x1.model_proposal(folder,'test','openai','xhigh'),zero())
                self.assertTrue((folder/'action.json').exists())
                reply['status']='incomplete'
                with self.assertRaises(RuntimeError):x1.model_proposal(folder,'test','openai','xhigh')

    def test_pear_image_request(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);obs=copy.deepcopy(self.obs);obs['capture_window_s']=1
            for arm in obs['robot_info']['arms']:arm['gripper_angle']=1
            x1.dump(folder/'observation.json',obs)
            for side in ('head','left','right'):
                (folder/side).mkdir();(folder/side/'rgb.jpg').write_bytes(b'JPEG-fixture')
            def fake(req,timeout):
                body=json.loads(req.data)
                self.assertEqual(body['model'],'qwen3_8_27b')
                self.assertTrue(body['chat_template_kwargs']['enable_thinking'])
                return io.BytesIO(json.dumps({'choices':[{'finish_reason':'stop','message':{'content':json.dumps(zero())}}]}).encode())
            with patch.dict(x1.os.environ,{'PEAR_BASE_URL':'http://localhost:8000/v1','PEAR_MODEL':'qwen3_8_27b'}),patch.object(x1.urllib.request,'urlopen',fake):
                self.assertEqual(x1.model_proposal(folder,'test','pear','xhigh'),zero())


if __name__=='__main__':unittest.main()
