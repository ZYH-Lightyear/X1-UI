"""Temporary, operator-stepped RoboAPI calibration adapter. Never runs a policy.

Each official console Test needs a fresh, one-use permit.json for its exact
side/stage/axis. Stop cancels and closes this calibration session; motors keep
holding their pose. Start/Home and policy action blocks are unavailable.
"""
import argparse, base64, json, shlex, subprocess, threading, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import jsonschema
from backend import Backend,NotReady
from geometry import finite,matrix_from_pose9
from server import make_server

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def check_native_stops(params,result):
    """A protected gripper opening may finish at its mechanical endpoint.

    Keep the native current limit active. This reports a finished attempt for
    the wizard's visual confirmation, never target_reached or calibration pass.
    Arm stops always require inspection. Empty-gripper endpoint contact/current
    outcomes require visual confirmation in the official wizard.
    """
    variant,cmd=next(iter(params.items()))
    gripper_endpoint=variant=='SetGripperReq' and cmd['angle'] in (0.,100.)
    review=False
    for r in result.get('resources',[]):
        if r.get('stopped_by_force'):
            raise RuntimeError('Native controller force stop; operator inspection required')
        if r.get('current_limit_reached') or r.get('contact_detected'):
            if not gripper_endpoint or r.get('resource') not in ('left_gripper','right_gripper'):
                raise RuntimeError('Native controller current/contact stop; operator inspection required')
            review=True
    return review


def validate_probe(body,permit):
    if set(body)!={'left_arm','right_arm','left_gripper','right_gripper'}:raise ValueError('Expected four action arrays')
    side=permit['side'];stage=permit['stage'];n=len(body['left_arm'])
    if side not in ('left','right') or stage not in ('probe','verify','gripper'):raise ValueError('Invalid permit')
    if not 2<=n<=120:raise ValueError('Invalid row count')
    data={}
    for s in ('left','right'):
        a=finite(body[s+'_arm'],(n,9));g=finite(body[s+'_gripper'],(n,1))
        for row in a:matrix_from_pose9(row)
        if np.max(abs(a[:,3:]-a[0,3:]))>1e-5:raise ValueError('Rotation is not a calibration translation')
        delta=a[-1,:3]-a[0,:3]
        if s!=side or stage=='gripper':
            if np.max(abs(a-a[0]))>1e-5:raise ValueError('Unselected arm must hold')
        else:
            distance_cm=permit.get('distance_cm',2)
            if distance_cm not in (2,5):raise ValueError('Unsupported probe distance')
            distance=distance_cm/100.
            if abs(np.linalg.norm(delta)-distance)>.00002:raise ValueError('Probe distance differs from permit')
            u=delta/distance;along=(a[:,:3]-a[0,:3])@u
            if np.max(np.linalg.norm(a[:,:3]-a[0,:3]-along[:,None]*u,axis=1))>1e-5 or np.any(np.diff(along)<-1e-6):raise ValueError('Probe must be straight and monotonic')
            if stage=='probe':
                expected=matrix_from_pose9(a[0])[:3,'xyz'.index(permit['axis'])]
            else:expected={'z':np.array([1,0,0]),'y':np.array([0,0,-1]),'x':np.array([0,-1,0])}[permit['axis']]
            # Actual direction is confirmed through the official wizard, not an extra numeric acceptance gate.
        if s==side and stage=='gripper':
            if not np.all((g>=0)&(g<=1)) or abs(g[-1,0]-permit['opening'])>1e-6:raise ValueError('Wrong gripper endpoint')
            direction=np.sign(g[-1,0]-g[0,0])
            if np.any(np.diff(g[:,0])*direction<-1e-6):raise ValueError('Non-monotonic gripper path')
        elif np.max(abs(g-g[0]))>1e-5:raise ValueError('Gripper must hold')
        data[s]=(a,g)
    return n,data


class CalibrationBackend(Backend):
    def __init__(self,config,log_dir,anchor):
        super().__init__(config,log_dir)
        self.anchor=anchor;self.closed=False;self.permit_path=self.log_dir/'permit.json'
        self.permit_path.unlink(missing_ok=True)
        self.schema=json.loads((ROOT/'work/ksystem-protocol-schema.txt').read_text())['methods']['execute_manipulation']['params']

    def info(self):
        d=super().info();d['mode']='calibration-only';d['joint_locks']=[]
        d['stop_semantics']='Cancel and close calibration session; motors hold, no folding or disable.'
        if self.closed:d['control_state']='stopped'
        return d

    def prepare_actions(self,body):
        with self.lock:
            if self.closed or self.unknown:raise NotReady('Calibration session stopped or uncertain')
            queue_path=self.log_dir/'approved-console-steps.json'
            queue=None
            if self.permit_path.exists():
                permit=json.loads(self.permit_path.read_text());self.permit_path.unlink()
            elif queue_path.exists():
                queue=json.loads(queue_path.read_text())
                if not queue:raise NotReady('All authorized calibration steps consumed')
                permit=queue[0]
            else:raise NotReady('No authorized calibration step')
            if not time.time()<permit['expires_at']<time.time()+3601:raise ValueError('Permit expired')
            n,arrays=validate_probe(body,permit)
            d=self.current();i=d['robot_info'];s=d['status']
            if d['server_boot_id']!=self.anchor['server_boot_id']:raise NotReady('Controller changed')
            if not self.is_started(d) or i['controller_running'] or i['stability_status']!='stable' or s['actions'] or s['hold_requested'] or s['cancel_requested']:raise NotReady('Robot busy or unavailable')
            if any(a['servo_active'] or a['teach_mode_enabled'] or a['running'] for a in i['arms']):raise NotReady('Other control mode active')
            empty_gripper_review=permit['stage']=='gripper' and permit.get('empty_gripper_visually_confirmed') is True
            selected_arm=('left','right').index(permit['side'])
            if any(a['grasped'] and not (empty_gripper_review and k==selected_arm) for k,a in enumerate(i['arms'])):raise NotReady('Grasped object requires inspection')
            self.observe()
            side=permit['side'];arm=('left','right').index(side)
            for k,which in enumerate(('left','right')):
                a,g=arrays[which];measured=np.array(self.frame_maps[which].observe(i['arms'][k]['ee_xquat_in_base']))
                self.log({'event':'official_sample_delta','side':which,'position_m':float(np.linalg.norm(a[0,:3]-measured[:3]))})
                # Official sample is measured; native worker refreshes q_ref at admission.
                self.log({'event':'cumulative_displacement','side':which,'distance_m':float(np.linalg.norm(np.array(i['arms'][k]['ee_xquat_in_base'][:3])-self.anchor['arms'][k]['ee_xquat_in_base'][:3]))})
            # Native arm_only IK holds the body; changes are retained in execution telemetry.
            if permit['stage']=='gripper':
                params={'SetGripperReq':{'arm_id':arm,'angle':100.*permit['opening'],'delta_angle':None,'max_current':.5,'timeout':3.,'check':True}}
            else:
                targets=[self.frame_maps[side].target(row) for row in arrays[side][0]]
                params={'FollowXquatTrajectoryReq':dict(arm_id=arm,xquats=targets,segment_durations_s=[1/30]*n,gpos=[],rotation_weights=[10,10,10],q_ref=i['arms'][arm]['qpos'],force_threshold=[20,20,20],position_frame='base_link',orientation_frame='base_link',ik_solver='numerical',ik_domain='arm_only',locked_joints=[],interpolation='linear',motion_planning=True,mode='precise',linear_velocity_mps=.01,angular_velocity_rad_s=.08,execution_policy='enqueue',completion_policy='settled',collision_exemptions=[])}
            jsonschema.validate(params,self.schema)
            name=permit['id'];dest=self.log_dir/(name+'.jsonl')
            if dest.exists():raise NotReady('Probe already attempted; no replay')
            dest.write_text(json.dumps({'event':'admitted','permit':permit,'actions':body})+'\n')
            if queue is not None:queue_path.write_text(json.dumps(queue[1:]))
            return {'params':params,'boot':d['server_boot_id'],'model_digest':self.config['expected_model_digest'],'review_q':i['motor_angles_rad'],'rows':n,'arm':arm,'log':str(dest),'epoch':self.epoch,'empty_gripper_visually_confirmed':empty_gripper_review}

    def prepare_lifecycle(self,op):
        if op!='stop':raise NotReady('Start/Home unavailable during calibration; current pose is preserved')
        return {}

    def remote(self,payload,log=None):
        src='import sys,types\n'
        for name,path in [('wire',HERE.parent/'x1_pear/vendor/wire.py'),('native',HERE/'native.py'),('pose_frames',HERE/'pose_frames.py')]:
            src+=f'm=types.ModuleType({name!r});sys.modules[{name!r}]=m;exec({path.read_text()!r},m.__dict__)\n'
        src+=(HERE/'commissioning_worker.py').read_text()
        code='import base64;exec(base64.b64decode('+repr(base64.b64encode(src.encode()).decode())+'))'
        cmd=['ssh','-T','-S',self.config['ssh']['socket'],'-o','BatchMode=yes','-o','ConnectTimeout=5',self.config['ssh']['host'],'python3 -u -c '+shlex.quote(code)]
        p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        errs=[]
        threading.Thread(target=lambda:errs.extend(p.stderr.readlines()),daemon=True).start()
        timer=threading.Timer(65,lambda:p.kill() if p.poll() is None else None);timer.start()
        result=None
        try:
            with self.lock:
                if not payload.get('cancel'):
                    if self.closed:raise RuntimeError('Stopped before remote admission')
                    self.active['process']=p
                p.stdin.write(json.dumps(payload)+'\n');p.stdin.flush()
            for line in p.stdout:
                if log:
                    with open(log,'a') as f:f.write(line)
                e=json.loads(line)
                if e['event'] in ('final','stopped'):result=e
            if p.wait()!=0 or result is None:raise RuntimeError('Native result unavailable: '+''.join(errs)[-1000:])
            return result
        finally:
            timer.cancel()
            if p.poll() is None:p.terminate()

    def execute(self,p):
        with self.lock:
            if self.closed or p['epoch']!=self.epoch:return {'status':'interrupted','executed_steps':0,'error':'Stopped before dispatch'}
            if self.active:raise NotReady('Another probe active')
            self.active={'boot':p['boot'],'done':threading.Event()}
        try:
            r=self.remote(p,p['log']);out=r['outcome'];result=out.get('result',{}).get('result',{})
            if r['stop_reason'] or out.get('error') or result.get('status')!=0:raise RuntimeError(r['stop_reason'] or out.get('error') or str(result))
            endpoint_review=check_native_stops(p['params'],result)
            # Receipt means trajectory finished, not calibration passed. Save actual
            # endpoint errors; require the operator to assess each official answer.
            variant,cmd=next(iter(p['params'].items()));after=r['after']['arms'][p['arm']]
            if variant=='FollowXquatTrajectoryReq':
                measured=np.array(after['ee_xquat_in_base']);target=np.array(cmd['xquats'][-1])
                error=np.linalg.norm(measured[:3]-target[:3]);angle=(Rotation.from_quat(measured[3:]).inv()*Rotation.from_quat(target[3:])).magnitude()
                self.log({'event':'endpoint_measurement','probe_log':p['log'],'position_error_m':float(error),'orientation_error_rad':float(angle),'accuracy_gate':False})
            else:
                self.log({'event':'gripper_measurement','probe_log':p['log'],'target':cmd['angle'],'actual':after['gripper_angle'],'grasped':after['grasped'],'accuracy_gate':False})
            return {'status':'completed','executed_steps':p['rows'],
                'native_terminal_reason':result.get('terminal_reason'),
                'gripper_endpoint_visual_confirmation_required':endpoint_review}
        except Exception as e:
            self.latch_unknown(str(e));self.closed=True
            try:self.cancel_owned('Calibration failed')
            except Exception as ce:self.log({'cancel_error':str(ce)})
            return {'status':'interrupted','error':str(e)}
        finally:
            with self.lock:
                self.active['done'].set();self.active=None

    def cancel_owned(self,reason):
        with self.lock:
            self.closed=True;self.epoch+=1;self.permit_path.unlink(missing_ok=True)
            active=self.active
            proc=active.get('process') if active else None
            if proc and proc.poll() is None:
                try:proc.stdin.write('cancel\n');proc.stdin.flush()
                except (OSError,ValueError):pass
        return self.remote({'boot':self.anchor['server_boot_id'],'cancel':True})

    def stop(self):
        self.cancel_owned('Operator stop')
        return {'status':'stopped','motors':'holding','session':'closed'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=18766);p.add_argument('--log-dir',type=Path,default=ROOT/'work/roboapi-calibration');a=p.parse_args()
    config=json.loads((HERE/'config.json').read_text());f=json.loads((a.log_dir/'preflight.json').read_text())['robot_info'];i=f['data']
    anchor={'server_boot_id':f['server_boot_id'],'arms':i['arms'],'body':i['motor_angles_rad'][18:21]}
    b=CalibrationBackend(config,a.log_dir,anchor);b.start_feeds()
    server=make_server(b,a.port,allow_motion=True)
    print('Calibration-only adapter; no joint locks; each test needs a one-use permit.',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close();b.close()

if __name__=='__main__':main()
