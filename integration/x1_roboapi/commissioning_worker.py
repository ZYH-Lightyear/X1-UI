"""In-memory native worker for one admitted calibration probe. No replay."""
import json, math, sys, threading, time
from native import Native, check_idle
from pose_frames import relative_pose


def run():
    a=json.loads(sys.stdin.readline()); n=Native(); w=Native()
    cancelled=threading.Event()
    if not a.get('cancel'):
        # EOF also means the supervising adapter disappeared: stop the probe.
        def supervise():
            sys.stdin.readline();cancelled.set()
        threading.Thread(target=supervise,daemon=True).start()
    emit_lock=threading.Lock()
    def emit(d):
        with emit_lock:print(json.dumps(d,allow_nan=False),flush=True)
    try:
        if n.boot!=a['boot'] or w.boot!=n.boot:raise RuntimeError('Controller changed')
        if a.get('cancel'):
            result=n.request('execute_manipulation',{'CancelReq':{'arm_id':None}},write=True,timeout=8)
            for _ in range(15):
                info=n.request('get_robot_info');s=n.request('get_status')
                if not info['controller_running'] and not s['actions'] and not any(x['running'] for x in info['arms']):
                    emit({'event':'stopped','result':result});return
                time.sleep(.1)
            raise RuntimeError('Cancel did not settle')
        if n.request('get_teleop_profile')['model_digest']!=a['model_digest']:raise RuntimeError('Model changed')
        before=n.request('get_robot_info');check_idle(n.request('get_status'),before)
        variant,body=next(iter(a['params'].items()));arm=body['arm_id'];other=1-arm
        if variant not in ('FollowXquatTrajectoryReq','SetGripperReq'):raise ValueError('Not a calibration command')
        emit({'event':'admission_sample_delta','joint_delta_rad':[x-y for x,y in zip(before['motor_angles_rad'],a['review_q'])]})
        if any(x['grasped'] and not (k==arm and variant=='SetGripperReq' and a.get('empty_gripper_visually_confirmed') is True) for k,x in enumerate(before['arms'])):raise RuntimeError('Object detected')
        max_travel=.04
        if variant=='FollowXquatTrajectoryReq':
            waypoints=body['xquats']
            distance=math.dist(waypoints[0][:3],waypoints[-1][:3])
            if abs(distance-.05)<.000021:
                max_travel=.05+.02  # Same 2 cm monitoring margin as a 2 cm probe.
            elif abs(distance-.02)>.000021:
                raise ValueError('Unsupported calibration travel')
            if body['locked_joints']!=[] or body['ik_domain']!='arm_only':raise ValueError('Unexpected calibration joint locks or IK domain')
            old=before['arms'][arm]['ee_xquat_in_base'];body['q_ref']=before['arms'][arm]['qpos']
            # arm_only planning must use the measured arm base, avoiding a
            # repeated base-frame offset when the torso hold reference differs.
            if body['position_frame']=='base_link' and body['orientation_frame']=='base_link':
                body['xquats']=[relative_pose(before['arm_base_xquat_in_base'],p) for p in body['xquats']]
                body['position_frame']=body['orientation_frame']='arm_base_link'
        else:
            if body['angle'] not in (0.,100.) or body['max_current']>.5:raise ValueError('Invalid gripper endpoint')
        emit({'event':'before','info':before,'params':a['params']})
        done=threading.Event();out={}
        def move():
            try:out['result']=n.request('execute_manipulation',a['params'],write=True,timeout=45,emit=emit)
            except Exception as e:out['error']=str(e)
            finally:done.set()
        if cancelled.is_set():raise RuntimeError('Cancelled before native dispatch')
        threading.Thread(target=move,daemon=True).start();start=time.monotonic();reason=None;last=0
        while not done.is_set():
            try:
                if cancelled.is_set():raise RuntimeError('Operator or supervising adapter stopped')
                info=w.request('get_robot_info',timeout=2);now=time.monotonic();j=info['arms'][arm]
                if info['sensor_stale'] or info['stability_status']!='stable':raise RuntimeError('Stale state or unstable')
                if any(x['faulted'] or x['disabled'] for x in info['arms']):raise RuntimeError('Arm fault or disabled')
                if max(abs(x-y) for x,y in zip(info['motor_angles_rad'][18:21],before['motor_angles_rad'][18:21]))>.035:raise RuntimeError('Body moved')
                if max(abs(x-y) for x,y in zip(info['arms'][other]['qpos'],before['arms'][other]['qpos']))>.035:raise RuntimeError('Other arm moved')
                if max(abs(x-y) for x,y in zip(j['qpos'],before['arms'][arm]['qpos']))>(.6 if variant=='FollowXquatTrajectoryReq' else .035):raise RuntimeError('Joint displacement exceeded bound')
                if math.dist(j['ee_xquat_in_base'][:3],before['arms'][arm]['ee_xquat_in_base'][:3])>max_travel:raise RuntimeError('EE moved beyond probe bound')
                if max(abs(x) for x in j['ee_extforce'])>25:raise RuntimeError('External force exceeded bound')
                if now-start>40:raise RuntimeError('Probe deadline exceeded')
                if now-last>.4:emit({'event':'monitor','elapsed_s':now-start,'qpos':j['qpos'],'ee':j['ee_xquat_in_base']});last=now
                done.wait(.1)
            except Exception as e:reason=str(e);break
        if reason or out.get('error'):
            emit({'event':'cancel','reason':reason or out['error']})
            emit({'event':'cancel_result','result':w.request('execute_manipulation',{'CancelReq':{'arm_id':None}},write=True,timeout=8)})
        done.wait(10)
        # Verify a stopped controller separately from action admission/completion.
        for _ in range(20):
            after=w.request('get_robot_info');status=w.request('get_status')
            if not after['controller_running'] and not status['actions'] and not any(x['running'] for x in after['arms']):break
            time.sleep(.1)
        else:reason=reason or 'Stopped state not confirmed'
        emit({'event':'final','before':before,'after':after,'status':status,'outcome':out,'stop_reason':reason})
    finally:w.close();n.close()

if __name__=='__main__':run()
