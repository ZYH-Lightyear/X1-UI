import copy
from types import SimpleNamespace
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import numpy as np
from roboapi.calibration.robot_client import DualRobotClient
from unittest.mock import patch

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from task_execution import TaskBackend
from task_preview import build_preview
from test_adapter import snapshot,actions,observation,http_server
import jsonschema


class TaskExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.b=TaskBackend(json.loads((HERE/'config.json').read_text()),self.temp.name,
                           HERE/'runtime/console/dual-calibration.json')
    def tearDown(self):self.temp.cleanup()

    def result(self):
        return {'status':0,'resources':[dict(resource=a,status=0,stage='completed',target_reached=True,
            stopped_by_force=False,contact_detected=False,current_limit_reached=False)
            for a in ('left_arm','right_arm')]}

    def test_success_and_native_protection(self):
        self.b.validate_native_result(self.result())
        for key in ('stopped_by_force','contact_detected','current_limit_reached'):
            r=self.result();r['resources'][0][key]=True
            with self.assertRaises(RuntimeError):self.b.validate_native_result(r)
        r=self.result();r['resources'][1]['target_reached']=False
        with self.assertRaises(RuntimeError):self.b.validate_native_result(r)
        with self.assertRaises(RuntimeError):self.b.validate_native_result({'status':0})

    def test_settled_residual_is_completed_without_claiming_pose_reached(self):
        r=self.result();left=r['resources'][0]
        left.update(target_reached=False,terminal_reason='best_effort_settled',tcp={'settled':True})
        self.b.validate_native_result(r)
        self.assertFalse(left['target_reached'])
        left['stopped_by_force']=True
        with self.assertRaises(RuntimeError):self.b.validate_native_result(r)

    def test_stop_holds_without_fold_or_disable(self):
        d=snapshot()
        responses=[dict(server_boot_id='boot',data=d[key]) for key in ('status','robot_info')]
        with patch.object(self.b,'call_native',side_effect=responses) as rpc:
            result=self.b.stop()
        self.assertFalse(result['motors_disabled'])
        self.assertEqual(rpc.call_args.args[0],'get_robot_info')
        self.assertTrue(rpc.call_args.kwargs['stop'])
        self.assertEqual(self.b.epoch,1)

    def test_stop_requires_complete_feedback(self):
        with patch.object(self.b,'call_native',return_value={'server_boot_id':'boot','data':{}}):
            with self.assertRaisesRegex(RuntimeError,'not confirmed'):
                self.b.stop()
        self.assertTrue(self.b.last_stop_error)

    def test_sdk_can_dispatch_again_after_delayed_stop_feedback(self):
        d=snapshot()
        responses=[dict(server_boot_id='boot',data=d[key]) for key in ('status','robot_info')]
        busy=copy.deepcopy(responses)
        busy[0]['data'].update(total_actions=1,actions=[{'action_id':'71'}])
        body={k:np.asarray(v) for k,v in actions(self.b.config,d['robot_info']).items()}
        results=[dict(status='interrupted',error='right_arm / force_threshold_reached'),
                 dict(status='completed',executed_steps=2)]
        with patch.object(self.b,'call_native',side_effect=busy+responses) as rpc, \
             patch.object(self.b,'prepare_actions',side_effect=lambda _:dict(epoch=self.b.epoch)), \
             patch.object(self.b,'execute',side_effect=results) as execute, http_server(self.b,True) as url:
            client=DualRobotClient(url)
            try:
                with self.assertRaisesRegex(RuntimeError,'force_threshold_reached'):
                    client.dispatch(body,stop_event=threading.Event())
                self.assertEqual(execute.call_count,1)
                self.assertIsNone(self.b.last_stop_error)
                self.assertEqual([c.args[0] for c in rpc.call_args_list],['get_status','get_robot_info']*2)
                observation(self.b)
                self.assertEqual(client.control_state(),'started')
                self.assertEqual(client.dispatch(body,stop_event=threading.Event()),(2,True))
            finally:
                client.close()

    def test_stop_cannot_cross_controller_boot(self):
        d=snapshot()
        with patch.object(self.b,'call_native',side_effect=[
                dict(server_boot_id='a',data=d['status']),dict(server_boot_id='b',data=d['robot_info'])]):
            with self.assertRaisesRegex(RuntimeError,'identity'):
                self.b.stop()
        self.assertTrue(self.b.last_stop_error)

    def test_start_has_no_camera_dependency_but_actions_do(self):
        self.b.controls=SimpleNamespace(action=SimpleNamespace(healthy=True),stop=SimpleNamespace(healthy=True))
        observation(self.b)
        self.b.images.clear()
        self.assertEqual(self.b.prepare_lifecycle('start')['lifecycle'],'start')
        with self.assertRaisesRegex(RuntimeError,'Waiting for camera'):
            self.b.ready_to_move()

    def test_planning_rejection_is_not_a_lost_action(self):
        self.b.controls=SimpleNamespace(action=SimpleNamespace(healthy=True),stop=SimpleNamespace(healthy=True))
        d=observation(self.b)
        boot=d['server_boot_id']
        def reject(method, params, **kw):
            self.assertTrue(kw['before_dispatch']())
            kw['on_accepted']({'action_id':'214'})
            result=dict(action_id='214',status=1,code='target_unreachable',stage='terminal_validation',
                        terminal_reason='failed',resources=[],execution_ids=[],execution_lineage_truncated=False)
            return dict(data=dict(result=result,server_boot_id=boot,action_id='214'))
        prepared=dict(boot=boot,epoch=0,params={},rows=32)
        with patch.object(self.b,'call_native',side_effect=reject) as rpc:
            receipt=self.b.execute(prepared)
        self.assertEqual(rpc.call_count,1)
        self.assertEqual(receipt,dict(status='interrupted',executed_steps=0,reason='target_unreachable'))
        self.assertFalse(self.b.unknown)
        self.b.ready_to_move()

    def test_external_cancellation_is_terminal_without_known_step_count(self):
        self.b.controls=SimpleNamespace(action=SimpleNamespace(healthy=True),stop=SimpleNamespace(healthy=True))
        boot=observation(self.b)['server_boot_id']
        def replaced(method, params, **kw):
            kw['on_accepted']({'action_id':'215'})
            result=dict(action_id='215',status=2,code='cancelled',stage='execution',
                        terminal_reason='cancelled',execution_ids=['162'],
                        resources=[dict(status=2,code='cancelled',resource='left_arm')])
            return dict(data=dict(result=result,server_boot_id=boot,action_id='215'))
        with patch.object(self.b,'call_native',side_effect=replaced) as rpc:
            receipt=self.b.execute(dict(boot=boot,epoch=0,params={},rows=32))
        self.assertEqual(rpc.call_count,1)
        self.assertEqual(receipt['reason'],'native_cancelled')
        self.assertEqual(receipt['server_boot_id'],boot)
        self.assertNotIn('executed_steps',receipt)
        self.assertFalse(self.b.unknown)
        self.assertFalse(self.b.review_file.exists())
        self.assertIsNone(self.b.active)

    def test_protection_interrupts_once_without_locking_next_request(self):
        self.b.controls=SimpleNamespace(action=SimpleNamespace(healthy=True),stop=SimpleNamespace(healthy=True))
        boot=observation(self.b)['server_boot_id']
        def stopped(method, params, **kw):
            kw['on_accepted']({'action_id':'25'})
            result=self.result()
            result.update(action_id='25',stage='completed',completion_policy='force_stop_settled')
            result['resources'][1].update(stopped_by_force=True,target_reached=False,
                                          terminal_reason='force_threshold_reached')
            return dict(data=dict(result=result,server_boot_id=boot,action_id='25'))
        with patch.object(self.b,'call_native',side_effect=stopped) as rpc:
            receipt=self.b.execute(dict(boot=boot,epoch=0,params={},rows=32))
            self.assertEqual(receipt['status'],'interrupted')
            self.assertEqual(receipt['completion_policy'],'force_stop_settled')
            self.assertIn('force_threshold_reached',receipt['error'])
            self.assertNotIn('executed_steps',receipt)
            self.assertFalse(self.b.review_file.exists())
            self.b.ready_to_move()
            self.assertEqual(rpc.call_count,1)

    def test_force_does_not_mask_native_fault(self):
        r=self.result()
        r.update(stage='completed',completion_policy='force_stop_settled')
        r['resources'][0].update(stopped_by_force=True,target_reached=False,
                                 terminal_reason='force_threshold_reached')
        for fault in (dict(current_limit_reached=True),dict(status=1,stage='failed')):
            mixed=copy.deepcopy(r)
            mixed['resources'][1].update(fault)
            with self.assertRaises(RuntimeError):
                self.b.validate_native_result(mixed)

    def test_only_unknown_motion_stays_blocked_after_restart(self):
        def reopen():
            return TaskBackend(self.b.config,self.temp.name,HERE/'runtime/console/dual-calibration.json')
        self.b.review_file.write_text(json.dumps({'kind':'protection'}))
        self.assertIsNone(reopen().info()['review_required'])
        self.b.latch_unknown('lost result')
        self.assertEqual(reopen().info()['review_required'],'unknown')
        self.b.review_file.write_text(json.dumps({'kind':'protection'}))
        with self.assertRaisesRegex(RuntimeError,'outcome unknown'):
            reopen().ready_to_move()

    def test_epoch_stop_prevents_stale_dispatch(self):
        self.b.epoch=2
        with patch('backend.rpc') as rpc:
            r=self.b.execute({'boot':'boot','epoch':1,'rows':32})
        rpc.assert_not_called();self.assertEqual(r['executed_steps'],0)

    def test_profile_binding_and_metadata(self):
        cfg=copy.deepcopy(self.b.config);cfg['arms']['left']['flange_to_ee_xyzw'][0]+=.01
        with self.assertRaises(ValueError):
            TaskBackend(cfg,self.temp.name,HERE/'runtime/console/dual-calibration.json')
        self.assertFalse(self.b.info()['motion_enabled'])
        self.assertTrue(self.b.config['geometry_verified'])

    def test_task_closes_partial_openings_and_preserves_explicit_release(self):
        info=snapshot()['robot_info'];body=actions(self.b.config,info,6)
        values=[.12,.27,.40,.55,.90,.99]
        for side in ('left','right'):body[side+'_gripper']=[[x] for x in values]
        out=build_preview(body,self.b.config,info)
        jsonschema.validate(out['native_request'],self.b.schema)
        req=out['native_request']['DualFollowXquatTrajectoryReq']
        for arm in range(2):
            self.assertEqual(req['gpos_'+str(arm)],[0,0,0,0,100,100])
            self.assertEqual(req['rotation_weights_'+str(arm)],[])
        self.assertEqual(req['ik_domain'],'arm_only')
        self.assertEqual(body['left_gripper'],[[x] for x in values])
        self.assertEqual(self.b.calibration_id,self.b.profile['robot_id'])

    def test_dual_plan_preserves_policy_waypoints_without_control_overrides(self):
        info=snapshot()['robot_info']
        info['arm_base_xquat_in_base']=[0.,0.,0.,0.,0.,0.,1.]
        body=actions(self.b.config,info,4)
        for i,row in enumerate(body['left_arm']):
            row[0]+=i*.001
        original=copy.deepcopy(body)
        chunk=self.b.build_chunk(body,{'robot_info':info})
        req=chunk['native_request']['DualFollowXquatTrajectoryReq']
        self.assertEqual(req['segment_durations_s'],[1/30]*4)
        self.assertEqual(body,original)
        for i,side in enumerate(('left','right')):
            for field in ('force_threshold','rotation_weights','q_ref'):
                self.assertEqual(req[f'{field}_{i}'],[])
            recovered=[self.b.frame_maps[side].observe(p) for p in req[f'xquats_{i}']]
            np.testing.assert_allclose(recovered,body[side+'_arm'],atol=1e-9)
        for field in ('linear_velocity_mps','angular_velocity_rad_s','mode_0','mode_1'):
            self.assertNotIn(field,req)


if __name__=='__main__':unittest.main()
