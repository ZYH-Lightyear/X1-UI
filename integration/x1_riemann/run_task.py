"""X1 RGB-D input and H20 transport for upstream Riemann-RUA. Only --live can execute commands."""
import argparse
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import json
import os
import signal
import subprocess
import time

from PIL import Image
import numpy as np
from robot import ROOT, X1Robot, OperatorStop
from observe import observe_rgbd
from recorder import Recorder
from x1_observation import export
from verify_official import verify

HERE = Path(__file__).resolve().parent
REMOTE = '/Knowin/agent_team/mnt/data/zyh/Riemann-RUA'
HOST = 'huoshanyun_h20'
PREFIX = 'cd '+REMOTE+' && export PYTHONPATH=$PWD/policy/Riemann-RUA/runtime/src CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 RIEMANN_RUA_API_BASE=http://127.0.0.1:18380/v1 && '
PYTHON = '../rua_gym/.venv/bin/python -Bu '


def load_snapshot(folder):
    images={k:Image.open(folder/(k+'.png')).convert('RGB') for k in ('head','left_wrist','right_wrist')}
    obs=json.loads((folder/'observation.json').read_text())
    packet=None
    if (folder/'head.npz').is_file():
        with np.load(folder/'head.npz',allow_pickle=False) as data:
            if int(data['stamp'])==obs.get('head_pair_timestamp_ns'):
                packet=dict(data)
    return images,obs,packet


def preview(robot, intent):
    tool,args,kw=intent['tool'],intent['args'],intent['kwargs']
    if tool=='goto':
        if kw.get('path')=='swing':
            return dict(status='intent only',intent=intent)
        params={k:kw[k] for k in ('by','pitch','yaw','roll','path','grip') if k in kw}
        reply=robot.goto(*args,**params,dry_run=True)
    elif tool=='gripper':
        reply=robot.gripper(*args,dry_run=True)
    else:
        return dict(status='intent only',intent=intent)
    return dict(status='preview',intent=intent,request=reply.request,executed=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('task', nargs='?')
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--live',action='store_true',help='Execute an official episode on the physical X1')
    mode.add_argument('--check-link',action='store_true',help='Read-only KSystem and H20 round trip')
    mode.add_argument('--snapshot',type=Path,help='Archived X1 observation directory, no camera connection')
    ap.add_argument('--no-record',action='store_true')
    args=ap.parse_args()
    if args.check_link:
        args.task='Read-only X1 connection check'
    elif not (args.task or '').strip():
        ap.error('task text required')
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    prefix='link-' if args.check_link else 'task-'
    run=ROOT.parent/'work/riemann-rua'/datetime.now().strftime(prefix+'%Y%m%d-%H%M%S-%f')
    run.mkdir(parents=True)
    print(run,flush=True)
    recording=not (args.check_link or args.no_record or args.snapshot)
    with (run/'events.jsonl').open('w') as stream, (Recorder(run) if recording else nullcontext()):
        def log(**event):
            print(json.dumps({'time':time.time(),**event},ensure_ascii=False),file=stream,flush=True)
        log(task=args.task,live=args.live,pid=os.getpid(),model='Riemann-RUA-27B',recording=recording,
            protocol='Official HarnessEpisode / X1',prompt_variant='x1',prompt_revision='x1-v4',
            source='snapshot' if args.snapshot else 'monitor')
        def capture(robot):
            images,obs,packet=robot.images,robot.obs,robot.depth
            seq=str(obs['sequence'])
            dest=run/seq
            dest.mkdir(exist_ok=True)
            for k,image in images.items(): image.save(dest/(k+'.png'))
            if packet is not None:
                np.savez_compressed(dest/'head.npz',**packet)
            log(head_depth=packet is not None,sequence=seq,stamp=obs.get('head_pair_timestamp_ns'))
            (dest/'observation.json').write_text(json.dumps(obs))
            folder=run/'rgb'
            export(folder,args.task,robot)
            return seq,folder
        robot=None
        try:
            connected=args.live or args.check_link
            if connected:
                robot=X1Robot(live=True,task=args.task)
                robot.sync_state()
                robot.start=robot.state()
                print('KSystem action and stop sessions connected', flush=True)
            else:
                robot=X1Robot(sample=load_snapshot(args.snapshot) if args.snapshot else observe_rgbd())
            seq,_=capture(robot)
            name='runs/x1/'+run.name
            subprocess.run(['scp','-qr',str(run/'rgb'),HOST+':'+REMOTE+'/'+name],check=True)
            if connected:
                from live_link import serve
                cmd=PREFIX+PYTHON+'runs/x1/x1_live.py '+name+(' --check-link' if args.check_link else '')
                serve(HOST,cmd,robot,args.live,capture,seq,log)
                robot.close()
                robot=None
                if args.check_link:
                    return
            else:
                cmd=PREFIX+PYTHON+'runs/x1/official_events.py '+name
                with subprocess.Popen(['ssh','-T','-o','BatchMode=yes',HOST,cmd],stdout=subprocess.PIPE,
                                      stdin=subprocess.DEVNULL,text=True) as process:
                    for line in process.stdout:
                        event=json.loads(line)
                        if 'inference_start' in event:
                            event['sequence']=seq
                        if 'intent' in event:
                            converted=preview(robot,event['intent'])
                            log(preview=converted)
                            print('X1 preview:',converted['status'],event['intent']['tool'],flush=True)
                        else:
                            log(**event)
                            if 'tool' in event: print('Official tool:',event['tool'],flush=True)
                    if process.wait(): raise RuntimeError('H20 episode failed; inspect '+name)
            subprocess.run(['scp','-qr',HOST+':'+REMOTE+'/'+name+'/results',str(run/'official')],check=True)
            records=verify(run)
            print('X1 variant requests verified:',sum(row['verified'] for row in records),'/',len(records))
        except (KeyboardInterrupt, OperatorStop) as exc:
            log(stopped=str(exc) or 'Operator interrupt')
            print('Session interrupted', flush=True)
            raise SystemExit(130)
        except Exception as exc:
            log(error=str(exc))
            raise
        finally:
            if robot is not None:
                robot.close()
            log(ended=True)


if __name__=='__main__':
    main()
