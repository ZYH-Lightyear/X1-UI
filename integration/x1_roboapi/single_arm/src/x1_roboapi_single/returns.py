"""Calibration-only finite path execution; never enables RoboAPI policy control.

A reviewed one-use permit names the measured return destination and the allowed
EE box. Each short segment runs through the existing native monitored worker.
No permit is created by importing this module or opening the console.
"""
import json
from pathlib import Path
import threading
import time
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

from . import ROOT
from geometry import matrix_from_pose7, pose9
from commissioning import CalibrationBackend


def native_targets(poses,mapping,permit):
    a=np.asarray(poses,dtype=float)
    if a.ndim!=2 or a.shape[1]!=7 or not 2<=len(a)<=1200 or not np.isfinite(a).all():raise ValueError('Invalid calibration path')
    if permit.get('arm_id')!=1 or permit.get('purpose')!='single-right-calibration-return':raise ValueError('Not a right calibration permit')
    if not time.time()<permit.get('expires_at',0)<time.time()+3601:raise ValueError('Calibration permit expired')
    goal=np.asarray(permit['destination_flange_wxyz'],dtype=float)
    if goal.shape!=(7,) or not np.isfinite(goal).all():raise ValueError('Invalid reviewed destination')
    if np.linalg.norm(a[-1,:3]-goal[:3])>1e-5 or abs(abs(a[-1,3:]@goal[3:])-1)>1e-5:raise ValueError('Destination differs from reviewed recorded pose')
    if np.max(abs(np.linalg.norm(a[:,3:],axis=1)-1))>1e-3:raise ValueError('Invalid quaternion')
    rotations=Rotation.from_quat(a[:,[4,5,6,3]])
    if np.max((rotations[0].inv()*rotations).magnitude())>np.deg2rad(2):raise ValueError('Plane return must preserve taught orientation')
    if np.max(np.linalg.norm(np.diff(a[:,:3],axis=0),axis=1))>.002:raise ValueError('Discontinuous calibration path')
    if np.sum(np.linalg.norm(np.diff(a[:,:3],axis=0),axis=1))>.6:raise ValueError('Calibration return is too long')
    targets=np.array([mapping.target(pose9(matrix_from_pose7(p[[0,1,2,4,5,6,3]]))) for p in a])
    box=np.asarray(permit['ee_box_base_m'],dtype=float)
    if box.shape!=(3,2) or not np.isfinite(box).all() or np.any(box[:,0]>=box[:,1]):raise ValueError('Invalid reviewed return corridor')
    if np.any(targets[:,:3]<box[:,0]) or np.any(targets[:,:3]>box[:,1]):raise ValueError('Outside reviewed return corridor')
    return targets


class ReturnPath:
    def __init__(self,hub):
        self.hub=hub;self.cancelled=threading.Event();self.lock=threading.RLock();self.bridge=None
    def stop(self):
        self.cancelled.set()
        with self.lock:
            if self.bridge is not None:self.bridge.cancel_owned('Right calibration return interrupted')
    def execute(self,poses):
        b=self.hub.backend
        permit_path=ROOT/'runtime/single-right/return-permit.json'
        permit=json.loads(permit_path.read_text())
        targets=native_targets(poses,b.frame_maps['right'],permit)
        initial=self.hub.current();i=initial['robot_info']
        if initial['server_boot_id']!=permit['server_boot_id']:raise RuntimeError('Controller restarted since path review')
        if self.cancelled.is_set():raise RuntimeError('Return cancelled before dispatch')
        # Claim once before any possible admission, never replay after a failure.
        run_dir=ROOT/'runtime/single-right/returns'/uuid.uuid4().hex
        run_dir.mkdir(parents=True);permit_path.replace(run_dir/'consumed-permit.json')
        (run_dir/'official-path.json').write_text(json.dumps(poses))
        anchor={'server_boot_id':initial['server_boot_id'],'arms':i['arms'],'body':i['motor_angles_rad'][18:21]}
        bridge=CalibrationBackend(b.config,run_dir,anchor)
        bridge.active={'boot':initial['server_boot_id'],'done':threading.Event()}
        with self.lock:
            self.bridge=bridge
            if self.cancelled.is_set():bridge.closed=True;raise RuntimeError('Return cancelled before native dispatch')
        try:
            # Use <= 2 cm native segments so the existing 4 cm live EE monitor
            # and per-segment joint/force checks remain unchanged.
            segments=[];begin=0
            for end in range(1,len(targets)):
                if np.linalg.norm(targets[end,:3]-targets[begin,:3])>=.018 or end==len(targets)-1:
                    segments.append(targets[begin:end+1].tolist());begin=end
            for index,segment in enumerate(segments):
                if self.cancelled.is_set():raise RuntimeError('Return cancelled')
                current=self.hub.current();info=current['robot_info']
                if max(abs(x-y) for x,y in zip(info['motor_angles_rad'][18:21],anchor['body']))>.035:raise RuntimeError('Body changed across return segments')
                if max(abs(x-y) for x,y in zip(info['arms'][0]['qpos'],anchor['arms'][0]['qpos']))>.035:raise RuntimeError('Left arm changed across return segments')
                if np.linalg.norm(np.array(segment[0][:3])-info['arms'][1]['ee_xquat_in_base'][:3])>.03:raise RuntimeError('Return path start no longer matches measured right EE')
                params={'FollowXquatTrajectoryReq':dict(arm_id=1,xquats=segment,segment_durations_s=[1/30]*len(segment),gpos=[],rotation_weights=[10,10,10],q_ref=info['arms'][1]['qpos'],force_threshold=[20,20,20],position_frame='base_link',orientation_frame='base_link',ik_solver='numerical',ik_domain='arm_only',locked_joints=[],interpolation='linear',motion_planning=True,mode='compliant',linear_velocity_mps=.01,angular_velocity_rad_s=.05,execution_policy='enqueue',completion_policy='settled',collision_exemptions=[])}
                import jsonschema
                jsonschema.validate(params,bridge.schema)
                r=bridge.remote({'params':params,'boot':initial['server_boot_id'],'model_digest':b.config['expected_model_digest'],'review_q':info['motor_angles_rad']},run_dir/f'{index:03d}.jsonl')
                outcome=r['outcome'];result=outcome.get('result',{}).get('result',{})
                if r['stop_reason'] or outcome.get('error') or result.get('status')!=0:raise RuntimeError(r['stop_reason'] or outcome.get('error') or 'Native return failed')
                if any(x.get('stopped_by_force') or x.get('contact_detected') or x.get('current_limit_reached') or x.get('target_reached') is False for x in result.get('resources',[])):raise RuntimeError('Native return stopped or did not reach its target')
                # Wait for the read-only feed to catch the action's final sensor sample.
                seq=int(r['after']['sensor_sequence']);deadline=time.monotonic()+2
                while int(self.hub.current()['robot_info']['sensor_sequence'])<seq:
                    if self.cancelled.is_set():raise RuntimeError('Return cancelled')
                    if time.monotonic()>deadline:raise RuntimeError('Feedback did not catch up')
                    time.sleep(.02)
        except Exception as e:
            bridge.latch_unknown(str(e))
            raise
        finally:
            with self.lock:self.bridge=None
