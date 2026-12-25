#!/usr/bin/env python3
"""X1 observation, model proposals and KSystem execution. Standard library CLI.

Only `run --execute` sends motion. Importing this module has no side effects.
"""
import argparse
import base64
import concurrent.futures
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
ARM_KEYS = ('x','y','z','roll','pitch','yaw')
PARTS = ('left_arm','right_arm','left_gripper','right_gripper')


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def remote(op, payload=None):
    source = (HERE/'vendor/wire.py').read_text()+'\n'+(HERE/'remote.py').read_text()
    code = 'import base64;exec(base64.b64decode('+repr(base64.b64encode(source.encode()).decode())+'))'
    command = 'python3 -c '+shlex.quote(code)
    if op == 'hands': command = 'ssh -T -o BatchMode=yes -o ConnectTimeout=8 handcam '+shlex.quote(command)
    argv = ['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=8']
    if os.getenv('X1_SSH_SOCKET'): argv += ['-S',os.environ['X1_SSH_SOCKET']]
    argv += [os.getenv('X1_SSH_HOST','root@192.168.88.30'), command]
    r = subprocess.run(argv, input=json.dumps({'op':op,**(payload or {})}).encode(),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       timeout=310 if op=='execute' else 65)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors='replace')[-3000:])
    if op in ('head','hands'): return r.stdout
    return json.loads(r.stdout)


def extract(data, dest):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            p = Path(name)
            if p.is_absolute() or '..' in p.parts: raise ValueError('Unsafe archive path')
            out = dest/p
            out.parent.mkdir(parents=True,exist_ok=True)
            out.write_bytes(z.read(name))


def capture(dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    started = time.time()
    before = remote('status')
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        futures = {pool.submit(remote, op): op for op in ('head','hands')}
        for f in concurrent.futures.as_completed(futures): extract(f.result(), dest)
    after = remote('status')
    if before['server_boot_id'] != after['server_boot_id']: raise RuntimeError('Controller restarted during capture')
    obs = {'capture_started_unix_s':started, 'received_unix_s':time.time(),
           'capture_window_s':time.time()-started, 'before':before, **after,
           'cross_camera_hardware_sync':False}
    dump(dest/'observation.json', obs)
    return obs


def rpy(q):
    x,y,z,w = q
    norm = math.sqrt(sum(a*a for a in q))
    if not .99 < norm < 1.01: raise ValueError('Invalid measured quaternion')
    x,y,z,w = [a/norm for a in q]
    pitch = math.asin(max(-1,min(1,2*(w*y-z*x))))
    return [math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),pitch,
            math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))]


def quat(angles):
    r,p,y = [a/2 for a in angles]
    cr,sr,cp,sp,cy,sy = math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
    return [sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy,
            cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy]


def validate_action(a):
    if not isinstance(a,dict) or set(a)!=set(PARTS): raise ValueError('Exactly four action parts required')
    for part in PARTS:
        keys = ARM_KEYS if part.endswith('_arm') else ('width',)
        if not isinstance(a[part],dict) or set(a[part])!=set(keys): raise ValueError('Invalid quantities: '+part)
        if any(type(v) not in (float,int) or not math.isfinite(v) for v in a[part].values()):
            raise ValueError('Action values must be finite numbers')
    return a


def parse_action(text):
    blocks = re.findall(r'```json\s*(.*?)\s*```',text,re.S)
    if blocks:
        if len(blocks)!=1 or text[text.rfind('```')+3:].strip(): raise ValueError('Exactly one final JSON block required')
        text = blocks[0]
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('Duplicate JSON key')
            d[k]=v
        return d
    return validate_action(json.loads(text,object_pairs_hook=unique))


def plan(action, obs, cfg):
    validate_action(action)
    arms = obs['robot_info']['arms']
    if len(arms)!=2: raise ValueError('Expected two arms')
    common = {'position_frame':'base_link','orientation_frame':'base_link','ik_domain':'auto',
        'motion_planning':True,'completion_policy':'settled','execution_policy':'enqueue',
        'linear_velocity_mps':cfg['linear_velocity_mps'], 'angular_velocity_rad_s':cfg['angular_velocity_rad_s']}
    targets, changed = [], []
    for i,part in enumerate(PARTS[:2]):
        d = action[part]
        xyz = [d[k]/100 for k in ARM_KEYS[:3]]
        dr = [d[k] for k in ARM_KEYS[3:]]
        if math.sqrt(sum(x*x for x in xyz)) > cfg['max_translation_m']:
            raise ValueError('Translation exceeds step bound')
        if max(map(abs,dr)) > cfg['max_rotation_rad']: raise ValueError('Rotation exceeds step bound')
        old = arms[i]['ee_xquat_in_base']
        angles = rpy(old[3:])
        if abs(angles[1]) > 1.48 and any(dr): raise ValueError('RPY near singularity; choose a different representation')
        pos = [old[j]+xyz[j] for j in range(3)]
        bounds = cfg.get('workspace_base_m')
        if bounds is not None and any(not lo<=x<=hi for x,(lo,hi) in zip(pos,bounds)):
            raise ValueError('Target outside configured workspace')
        targets.append({'target_xyz':pos,'target_quat':quat([angles[j]+dr[j] for j in range(3)]),
                        'gpos':[],'rotation_weights':[],'q_ref':[],'force_threshold':[]})
        changed.append(any(d.values()))
    commands=[]
    if all(changed):
        p = dict(common)
        for i,t in enumerate(targets): p.update({k+'_'+str(i):v for k,v in t.items()})
        commands.append({'DualXquatMoveReq':p})
    elif any(changed):
        i=changed.index(True)
        commands.append({'XquatMoveReq':{**common,**targets[i],'arm_id':i}})
    for i,part in enumerate(PARTS[2:]):
        width=action[part]['width']
        if width:
            cal=cfg['grippers'][str(i)]
            target=cal['open_native' if width>0 else 'close_native']
            if target is None or cal['max_current'] is None:
                raise ValueError('Gripper endpoints/current not calibrated; no command generated')
            commands.append({'SetGripperReq':{'arm_id':i,'angle':target,'timeout':5.,'check':True,'max_current':cal['max_current']}})
    return {'commands':commands,'server_boot_id':obs['server_boot_id'],
            'reference_arms':arms,'workspace_configured':cfg.get('workspace_base_m') is not None,
            'note':'Offline conversion only. Bounds do not prove the path is collision-free.'}


def state_for_model(obs):
    out={}
    for i,side in enumerate(('left','right')):
        a=obs['robot_info']['arms'][i]; q=a['ee_xquat_in_base']
        out[side+'_arm']=dict(zip(ARM_KEYS,[v*100 for v in q[:3]]+rpy(q[3:])))
        out[side+'_gripper']={'position_native':a['gripper_angle'],'width_cm':None,'grasped_signal':a.get('grasped')}
    return out


def observation_ready(obs):
    from remote import healthy
    healthy(obs)
    healthy(obs['before'])
    old=obs['before']['robot_info'];new=obs['robot_info']
    if old['sensor_sequence']==new['sensor_sequence']:raise RuntimeError('Sensor sequence did not advance')
    if not 0 <= obs['robot_monotonic_ns']-int(new['sample_timestamp_ns']) < 250_000_000:
        raise RuntimeError('Robot state timestamp too old or clock domain changed')
    for a,b in zip(old['arms'],new['arms']):
        p,q=a['ee_xquat_in_base'],b['ee_xquat_in_base']
        if sum((p[i]-q[i])**2 for i in range(3))**.5>.005 or abs(sum(p[i]*q[i] for i in range(3,7)))<.999:
            raise RuntimeError('Robot moved during sequential camera capture')


def model_proposal(folder, task, provider, effort, history=None):
    folder=Path(folder);obs=json.loads((folder/'observation.json').read_text())
    content=[{'type':'text','text':json.dumps({'task':task,'state':state_for_model(obs),
        'capture_window_s':obs['capture_window_s'], 'history':history or [],
        'camera_note':'Views are sequential, not hardware synchronized. Hand images use the left optical eye.'})}]
    for name in ('head','left','right'):
        content.append({'type':'text','text':name+' camera'})
        url='data:image/jpeg;base64,'+base64.b64encode((folder/name/'rgb.jpg').read_bytes()).decode()
        content.append({'type':'image_url','image_url':{'url':url}})
    prompt=(HERE/'prompts/x1-system.md').read_text()
    if provider=='openai':
        endpoint=os.getenv('OPENAI_BASE_URL','https://api.openai.com/v1').rstrip('/')+'/responses'
        key=os.environ['OPENAI_API_KEY']; model=os.getenv('OPENAI_MODEL','gpt-6-astra')
        converted=[{'type':'input_text','text':v['text']} if v['type']=='text' else
                   {'type':'input_image','image_url':v['image_url']['url']} for v in content]
        payload={'model':model,'instructions':prompt,'input':[{'role':'user','content':converted}],
                 'reasoning':{'effort':effort},'max_output_tokens':32768,'store':False}
    else:
        if effort!='xhigh':raise ValueError('This PEAR adapter follows the upstream xhigh recipe')
        endpoint=os.environ['PEAR_BASE_URL'].rstrip('/')+'/chat/completions'
        key=os.getenv('PEAR_API_KEY','EMPTY');model=os.getenv('PEAR_MODEL','qwen3_8_27b')
        payload={'model':model,'messages':[{'role':'system','content':prompt},{'role':'user','content':content}],
                 'max_tokens':32768, 'chat_template_kwargs':{'enable_thinking':True,'reasoning_effort':effort}}
    req=urllib.request.Request(endpoint,data=json.dumps(payload).encode(),headers={
        'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=240) as r: result=json.load(r)
    if provider=='openai':
        if result.get('status')!='completed': raise RuntimeError('Model response incomplete')
        text='\n'.join(c['text'] for item in result.get('output',[]) if item.get('type')=='message'
                       for c in item.get('content',[]) if c.get('type')=='output_text')
    else:
        choice=result['choices'][0]
        if choice.get('finish_reason')!='stop': raise RuntimeError('Model response truncated')
        text=choice['message']['content']
    action=parse_action(text)
    # Store only the structured action and usage; do not request or persist hidden reasoning.
    dump(folder/'action.json',action)
    dump(folder/'model-meta.json',{'provider':provider,'model':model,'effort':effort,'usage':result.get('usage')})
    return action


def load_config(path):
    c=json.loads(Path(path).read_text())
    for k in ('max_translation_m','max_rotation_rad','linear_velocity_mps','angular_velocity_rad_s'):
        if type(c[k]) not in (int,float) or not math.isfinite(c[k]) or c[k]<=0: raise ValueError('Invalid '+k)
    bounds=c.get('workspace_base_m')
    if bounds is not None:
        if len(bounds)!=3 or any(len(b)!=2 or any(type(x) not in (float,int) or not math.isfinite(x) for x in b) or b[0]>=b[1] for b in bounds):
            raise ValueError('Workspace requires three finite [min,max] intervals')
    for cal in c['grippers'].values():
        if 'open_rad' in cal or 'close_rad' in cal:
            raise ValueError('Legacy gripper unit labels are ambiguous; verify native units and migrate to open_native/close_native')
        for key,value in cal.items():
            if value is not None and (type(value) not in (float,int) or not math.isfinite(value)): raise ValueError('Invalid gripper '+key)
        if cal['max_current'] is not None and cal['max_current']<=0:raise ValueError('Invalid gripper current')
    return c


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('status')
    sub.add_parser('cancel',help='Cancel controller resources; requires exclusive task ownership')
    c=sub.add_parser('capture');c.add_argument('--out',required=True)
    a=sub.add_parser('plan');a.add_argument('--observation',required=True);a.add_argument('--action',required=True)
    a.add_argument('--config',default=str(HERE/'config.example.json'));a.add_argument('--out',required=True)
    for name in ('infer','run'):
        a=sub.add_parser(name);a.add_argument('--task',required=True)
        a.add_argument('--provider',choices=['openai','pear'],default='openai')
        a.add_argument('--effort',choices=['low','medium','high','xhigh','max'],default='xhigh')
        if name=='infer':a.add_argument('--observation-dir',required=True)
        else:
            a.add_argument('--out',required=True);a.add_argument('--steps',type=int,default=10)
            a.add_argument('--config',default=str(HERE/'config.example.json'));a.add_argument('--execute',action='store_true')
    args=p.parse_args()
    if args.cmd in ('status','cancel'):print(json.dumps(remote(args.cmd),ensure_ascii=False,indent=2))
    elif args.cmd=='capture':
        capture(args.out);print('Saved observation to '+args.out)
    elif args.cmd=='plan':
        result=plan(json.loads(Path(args.action).read_text()),json.loads(Path(args.observation).read_text()),load_config(args.config))
        dump(args.out,result);print('Saved offline plan to '+args.out)
    elif args.cmd=='infer':
        model_proposal(args.observation_dir,args.task,args.provider,args.effort)
        print('Saved action proposal; no motion sent')
    elif args.cmd=='run':
        cfg=load_config(args.config)
        if not 1<=args.steps<=25:raise ValueError('Steps must be 1..25')
        if args.execute and cfg.get('workspace_base_m') is None:
            raise ValueError('Measure and configure workspace_base_m before execution')
        root=Path(args.out);root.mkdir(parents=True,exist_ok=False);history=[]
        for step in range(args.steps):
            if (root/'STOP').exists():break
            folder=root/('%03d'%step);obs=capture(folder)
            if args.execute:observation_ready(obs)
            action=model_proposal(folder,args.task,args.provider,args.effort,history)
            proposal=plan(action,obs,cfg);dump(folder/'plan.json',proposal)
            if not args.execute:
                print('Preview completed; no motion sent. '+str(folder));break
            if (root/'STOP').exists():break
            if time.time()-obs['capture_started_unix_s']>300:raise RuntimeError('Observation expired during model inference')
            if not proposal['commands']:
                print('Model proposed no change; stopped without claiming task success');break
            result=remote('execute',proposal);dump(folder/'execution.json',result)
            history.append({'step':step,'observed_state':state_for_model(obs),'action':action,
                            'execution_results':result['results'],'measured_after':state_for_model(result['after'])})
        print('Loop ended. See recorded frames and results; task success needs verification.')


if __name__=='__main__':main()
