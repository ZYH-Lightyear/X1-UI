"""Offline tests. Fake hardware only; official client and real HTTP serialization."""
import base64
from contextlib import contextmanager
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import httpx
import jsonschema
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from roboapi.calibration.robot_client import DualRobotClient,decode_observation

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from backend import Backend,NotReady
from geometry import FrameMap,GripperMap,matrix_from_pose7,matrix_from_pose9,pose7,plan_block
from server import make_server
from settings import validate
from worker import capture_age_seconds


def config():return json.loads((HERE/'config.json').read_text())


def snapshot():
    # Historic sample is used ONLY as an offline test fixture, never served live.
    d=json.loads((HERE.parents[1]/'work/x1-integration-check-20261210/final-status.json').read_text())
    d.update(kind='state',machine_id=config()['machine_id'],model_name=config()['model_name'],model_digest=config()['expected_model_digest'])
    return d


def observation(backend):
    d=snapshot();backend.update(d)
    b=io.BytesIO();Image.new('RGB',(8,6),(1,2,3)).save(b,format='PNG')
    image='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
    for i,name in enumerate(('ego','left','right')):
        backend.update({'kind':'camera','name':name,'image':image,'source_age_s':.01,'capture_seq':i+1})
    return d


def actions(c,info,rows=2):
    body={}
    for i,side in enumerate(('left','right')):
        p=FrameMap(c['arms'][side]).observe(info['arms'][i]['ee_xquat_in_base'])
        body[side+'_arm']=[p[:] for _ in range(rows)]
        body[side+'_gripper']=[[.25] for _ in range(rows)]
    return body


@contextmanager
def http_server(backend,allow_motion=False):
    s=make_server(backend,0,allow_motion);thread=threading.Thread(target=s.serve_forever,daemon=True);thread.start()
    try:yield f'http://127.0.0.1:{s.server_port}'
    finally:s.shutdown();s.server_close();thread.join(2)


class GeometryTests(unittest.TestCase):
    def test_camera_age_uses_raw_clock_not_adjusted_monotonic(self):
        with patch('worker.time.clock_gettime_ns',return_value=2_000_000_000) as raw,patch('worker.time.monotonic_ns',return_value=3_500_000_000) as adjusted,patch('worker.time.CLOCK_MONOTONIC_RAW',4,create=True):
            self.assertAlmostEqual(capture_age_seconds(1_960_000_000),.04)
            raw.assert_called_once_with(4);adjusted.assert_not_called()
    def test_flange_roundtrip_with_right_mirror(self):
        c=config();info=snapshot()['robot_info']
        for i,side in enumerate(('left','right')):
            f=FrameMap(c['arms'][side]);source=info['arms'][i]['ee_xquat_in_base']
            actual=f.observe(source)
            self.assertAlmostEqual(np.linalg.norm(np.array(actual[:3])-source[:3]),np.hypot(.175,.01))
            np.testing.assert_allclose(matrix_from_pose7(f.target(actual)),matrix_from_pose7(source),atol=1e-12)
        np.testing.assert_allclose(FrameMap(c['arms']['right']).flange_ee[:3,3],[.175,.01,0],atol=1e-8)

    def test_rot6d_is_column_major(self):
        p=[.1,.2,.3,0,1,0,-1,0,0]
        np.testing.assert_allclose(matrix_from_pose9(p)[:3,:3],Rotation.from_euler('z',90,degrees=True).as_matrix(),atol=1e-12)
        for bad in ([0]*9,[0,0,0,1,0,0,1,0,0],[float('nan')]*9):
            with self.assertRaises(ValueError):matrix_from_pose9(bad)

    def test_gripper_both_directions_and_piecewise(self):
        for native,opening in [([0,40,100],[0,.5,1]),([0,100],[1,0])]:
            g=GripperMap({'native_values':native,'openings':opening})
            for x in (0,.25,.5,.75,1):self.assertAlmostEqual(g.observe(g.target(x)),x)
            with self.assertRaises(ValueError):g.target(1.1)

    def test_gripper_sensor_overshoot_is_clipped_in_both_directions(self):
        for opening in ([0,1],[1,0]):
            g=GripperMap({'native_values':[0,100],'openings':opening})
            self.assertEqual(g.observe(-.2),opening[0])
            self.assertEqual(g.observe(100.02),opening[1])
            self.assertAlmostEqual(g.observe(30),opening[0]+.3*(opening[1]-opening[0]))
            with self.assertRaises(ValueError):g.observe(float('nan'))

    def test_native_trajectory_matches_schema_and_maps_grippers(self):
        c=config();c['workspace_base_m']=[[-2,2],[-2,2],[0,2]];info=snapshot()['robot_info']
        body=actions(c,info);p=plan_block(body,c,info)['DualFollowXquatTrajectoryReq']
        schema=json.loads((HERE.parents[1]/'work/ksystem-protocol-schema.txt').read_text())
        fields=schema['methods']['execute_manipulation']['params']['$defs']['manipulation__wire_detail__DualFollowXquatTrajectoryReqFields']
        jsonschema.validate({'DualFollowXquatTrajectoryReq':p},schema['methods']['execute_manipulation']['params'])
        self.assertFalse(set(fields['required'])-set(p));self.assertFalse(set(p)-set(fields['properties']))
        self.assertEqual(p['gpos_0'],[25,25]);self.assertEqual(p['segment_durations_s'],[1/30]*2)
        self.assertTrue(p['motion_planning']);self.assertEqual(p['ik_domain'],'auto')

    def test_reject_discontinuity_and_mismatched_rows(self):
        c=config();c['workspace_base_m']=[[-2,2],[-2,2],[0,2]];info=snapshot()['robot_info']
        body=actions(c,info);body['left_arm'][0][0]+=.05
        with self.assertRaisesRegex(ValueError,'Discontinuous'):plan_block(body,c,info)
        body=actions(c,info);body['right_gripper']=[]
        with self.assertRaises(ValueError):plan_block(body,c,info)

    def test_block_bound_even_for_small_individual_steps(self):
        c=config();c['workspace_base_m']=[[-2,2],[-2,2],[0,2]];info=snapshot()['robot_info']
        body=actions(c,info,10)
        for i,p in enumerate(body['left_arm']):p[0]+=.01*(i+1)
        with self.assertRaisesRegex(ValueError,'Block displacement'):plan_block(body,c,info)


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.c=config();self.b=Backend(self.c,self.tmp.name)
    def tearDown(self):self.tmp.cleanup()

    def test_no_synthetic_state(self):
        self.assertEqual(self.b.info()['control_state'],'stopped')
        with self.assertRaises(NotReady):self.b.observe()

    def test_observation_official_decoder(self):
        observation(self.b);self.assertEqual(self.b.info()['control_state'],'started')
        out=decode_observation(self.b.observe())
        self.assertEqual(len(out['state_eepose']),20)
        self.assertEqual(out['camera_left'].shape,(6,8,3))
        self.assertFalse(out['x1_metadata']['hardware_synchronized'])

    def test_stale_state_and_camera_rejected(self):
        observation(self.b);self.b.seq_changed_at-=2
        with self.assertRaisesRegex(NotReady,'stale'):self.b.observe()
        self.b.seq_changed_at=time.monotonic();frame,t=self.b.images['left'];self.b.images['left']=(frame,t-2)
        with self.assertRaisesRegex(NotReady,'Stale camera'):self.b.observe()

    def test_identity_change_clears_cached_state(self):
        d=observation(self.b);d['machine_id']='different';self.b.update(d)
        self.assertEqual(self.b.info()['control_state'],'stopped')

    def test_controller_model_change_rejects_observation(self):
        d=observation(self.b);d['model_digest']='different';self.b.update(d)
        with self.assertRaises(NotReady):self.b.observe()

    def test_default_config_cannot_enable_motion(self):
        validate(self.c)
        with self.assertRaisesRegex(ValueError,'Commissioning incomplete'):validate(self.c,True)
        observation(self.b)
        with self.assertRaises(NotReady):self.b.prepare_lifecycle('stop')
        with self.assertRaises(NotReady):self.b.prepare_actions(actions(self.c,snapshot()['robot_info']))

    def test_unknown_admission_is_persistent_and_never_replayed(self):
        prepared={'method':'execute_manipulation','params':{},'boot':'boot','rows':3,'epoch':0}
        with patch('backend.rpc',side_effect=TimeoutError('lost admission')) as call:
            out=self.b.execute(prepared)
        self.assertEqual(call.call_count,1);self.assertIn('error',out);self.assertNotIn('executed_steps',out)
        self.assertTrue(Backend(self.c,self.tmp.name).unknown)

    def test_only_success_reports_all_rows(self):
        prepared={'method':'execute_manipulation','params':{},'boot':'boot','rows':3,'epoch':0}
        with patch('backend.rpc',return_value={'data':{'result':{'status':0}}}):out=self.b.execute(prepared)
        self.assertEqual(out,{'status':'completed','executed_steps':3})

    def test_stop_epoch_rejects_undispatched_action(self):
        prepared={'method':'execute_manipulation','params':{},'boot':'boot','rows':3,'epoch':0};self.b.epoch=1
        with patch('backend.rpc') as call:out=self.b.execute(prepared)
        call.assert_not_called();self.assertEqual(out['executed_steps'],0)


class FakeBackend:
    def __init__(self):self.calls=[];self.executing=threading.Event();self.release=threading.Event();self.delay=0
    def info(self):return {'calibration_id':'OFFLINE-TEST-ONLY','control_state':'started'}
    def prepare_actions(self,b):self.calls.append('prepare');return b
    def prepare_lifecycle(self,op):self.calls.append('prepare_'+op);return {}
    def execute(self,b):
        self.calls.append('execute');self.executing.set()
        if self.delay:self.release.wait(self.delay)
        return {'status':'completed','executed_steps':len(b.get('left_arm',[]))}
    def stop(self):self.calls.append('stop');self.release.set();return {'status':'stopped'}
    def log(self,x):pass
    def latch_unknown(self,x):self.calls.append('unknown')
    def cancel_owned(self,x):self.release.set()


class HTTPTests(unittest.TestCase):
    def test_failed_stop_is_service_failure_not_invalid_success_receipt(self):
        b=FakeBackend()
        with patch.object(b,'stop',side_effect=RuntimeError('session_capacity')):
            with http_server(b,True) as url, httpx.Client(trust_env=False) as client:
                r=client.post(url+'/v1/stop',json={})
                self.assertEqual(r.status_code,503)
                self.assertEqual(r.json()['error'],'session_capacity')
                c=DualRobotClient(url)
                try:
                    with self.assertRaisesRegex(RuntimeError,'HTTP 503') as caught:c.stop()
                    self.assertNotIn('Invalid stop receipt',str(caught.exception))
                finally:c.close()

    def test_all_motion_routes_locked_before_backend(self):
        b=FakeBackend()
        with http_server(b) as url, httpx.Client(trust_env=False) as client:
            for path in ('start','home','stop','actions'):
                r=client.post(url+'/v1/'+path,json={});self.assertEqual(r.status_code,423)
            self.assertFalse(client.get(url+'/v1/info').json()['motion_enabled'])
        self.assertEqual(b.calls,[])

    def test_cross_origin_rejected(self):
        with http_server(FakeBackend()) as url, httpx.Client(trust_env=False) as client:
            self.assertEqual(client.get(url+'/v1/info',headers={'Origin':'https://example.com'}).status_code,403)

    def test_real_official_client_can_dispatch_with_fake_hardware(self):
        b=FakeBackend();body={k:np.zeros((2,9 if k.endswith('arm') else 1)) for k in ('left_arm','right_arm','left_gripper','right_gripper')}
        with http_server(b,True) as url:
            c=DualRobotClient(url)
            try:
                self.assertEqual(c.control_state(),'started')
                self.assertEqual(c.dispatch(body,stop_event=threading.Event()),(2,True))
            finally:c.close()
        self.assertEqual(b.calls,['prepare','execute'])

    def test_headers_precede_completion_and_stop_preempts_slot(self):
        b=FakeBackend();b.delay=10
        with http_server(b,True) as url, httpx.Client(trust_env=False,timeout=2) as client:
            with client.stream('POST',url+'/v1/actions',json={'left_arm':[[0]*9]}) as r:
                self.assertEqual(r.status_code,200);self.assertTrue(b.executing.wait(1))
                busy=client.post(url+'/v1/actions',json={'left_arm':[[0]*9]});self.assertEqual(busy.status_code,409)
                stopped=client.post(url+'/v1/stop',json={});self.assertEqual(stopped.json()['status'],'stopped')
                self.assertEqual(json.loads(r.read())['status'],'completed')
        self.assertIn('stop',b.calls)


if __name__=='__main__':unittest.main(verbosity=2)
