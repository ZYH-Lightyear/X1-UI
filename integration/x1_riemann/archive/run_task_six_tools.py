"""Run the local X1 observation / Riemann tool / KSystem receipt loop."""
import argparse
import base64
import io
import json
import os
import signal
import subprocess
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from contextlib import nullcontext
from recorder import Recorder
from inference import stream_calls

import cv2
import numpy as np

from robot import ARMS, OperatorStop, ROOT, X1Robot

URL = 'http://127.0.0.1:18380/v1/chat/completions'
MODEL = 'Riemann-RUA-27B'
SYSTEM = """You are Riemann-RUA controlling X1 with KSystem. Use one named tool per turn.
Use the latest images and measured state to work on the task. Previous outcomes are history.
Coordinates are metres in a world frame at the base: +x right, +y forward, +z up.
The table height is unknown. The head view has depth. Wrist RGB helps inspect alignment.
Head coordinates are original pixels, x=0..447, y=0..251 from top left. Use the grid labels.
The color-region list contains pixel hints only. Identify objects from the pictures.
Use measure on relevant objects before approaching. Check the reported RGB
and green ring in the returned crop against your intended object. Each measurement is a
visible surface point, not a complete object or a grasp pose. A grasp needs aligned jaws.
goto translates the selected hand's nominal grasp point and holds orientation.
Only use goto_pose to change orientation. Angles are degrees, [pitch,yaw,roll].
Pitch 90 points down. Yaw 0 at pitch 0 points forward. Torso is fixed.
For pick and place only: open before grasping, approach from above, close, inspect holding and
wrist images, lift, transfer above the destination, lower, release and verify the scene.
If a move did not complete, revise the plan using the new observations.
Check the actual pose and grasp after each action. Never report completion from a request alone.
Use finish when done, partially complete, or stuck. Never output Python or shell code."""


def tool(name, description, fields, required):
    return dict(type='function', function=dict(name=name, description=description, parameters=dict(
        type='object', properties=fields, required=required, additionalProperties=False)))


NUM = {'type':'number'}
ARM = {'type':'string', 'enum':list(ARMS)}
PIXEL = {'x':{'type':'integer'}, 'y':{'type':'integer'}}
FINISH = tool('finish', 'End this task and report the actual outcome.',
              {'status':{'type':'string', 'enum':['done','keep_partial','stuck']},
               'summary':{'type':'string'}}, ['status','summary'])
TOOLS = [
    tool('look', 'Enlarge a head image region around a pixel. Labels stay in original pixels.',
         PIXEL, ['x','y']),
    tool('measure', 'Read head depth at pixel (x,y). Optional region=true uses a color region centroid.',
         {**PIXEL, 'region':{'type':'boolean'}}, ['x','y']),
    tool('goto', 'Translate to absolute world x,y,z in metres. Keep current orientation and opening.',
         {'arm':ARM, 'x':NUM, 'y':NUM, 'z':NUM}, ['arm','x','y','z']),
    tool('goto_pose', 'Change orientation and move to absolute world x,y,z. Angles in degrees.',
         {'arm':ARM, **{k:NUM for k in ('x','y','z','pitch','yaw','roll')}}, ['arm','x','y','z','pitch','yaw','roll']),
    tool('gripper', 'Open or close the specified gripper.',
         {'arm':ARM,'opening':{'type':'string','enum':['open','close']}}, ['arm','opening']),
    FINISH,
]
MOTIONS = {'goto','goto_pose','gripper'}


def picture(name, image):
    buf = io.BytesIO()
    image.save(buf, format='JPEG', quality=92)
    data = base64.b64encode(buf.getvalue()).decode()
    return [dict(type='text', text=name), dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+data))]


def brief_state(robot):
    state = robot.state()
    return {arm: {k:getattr(getattr(state, arm), k) for k in ('at','angles','opening','holding')}
            for arm in ARMS}


def image_hints(rgb):
    """Advisory image coordinates only. No snap-to or admission logic for commands."""
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    _, mask = cv2.threshold(saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    hints = []
    for i in np.argsort(-stats[1:, 4])[:8] + 1:
        hints.append(dict(pixel=centers[i].round().astype(int).tolist(),
                          box_xywh=stats[i, :4].tolist(),
                          rgb=np.median(rgb[labels == i], axis=0).astype(int).tolist()))
    return hints


def prompt(robot, task, history, crop):
    content = [dict(type='text', text='Task: '+task+'\nCurrent measured state: '+json.dumps(brief_state(robot))+
                    '\nHead color regions: '+json.dumps(image_hints(robot.image('head'))))]
    content += picture('Head 448x252. Grid every 40 pixels.', robot.look('head',grid=True,zoom=2))
    for arm in ARMS:
        content += picture(arm+' wrist RGB', robot.look(arm))
    if crop is not None:
        content += picture('Head crop; read original pixel labels.', crop)
    return dict(model=MODEL, messages=[dict(role='system',content=SYSTEM),
                                      dict(role='user',content='Task: '+task), *history,
                                      dict(role='user',content=content)],
                tools=TOOLS, tool_choice='required', parallel_tool_calls=False,
                temperature=0, max_tokens=2048, chat_template_kwargs={'enable_thinking':True})


def predict(body, emit=lambda _:None):
    return stream_calls(URL, body, emit)


def invoke(robot, name, args, *, live):
    if name in ('look','measure'):
        x,y = args['x'],args['y']
        w,h = robot.images['head'].size
        box = max(0,x-80),max(0,y-60),min(w,x+80),min(h,y+60)
        if name == 'look':
            return dict(head_crop_xyxy=box), robot.look('head',crop=box,zoom=3,grid=True)
        target = robot.find('head',at=(x,y))[0] if args.get('region') else ('head',(x,y))
        point = robot.measure(target)
        u,v = map(round,point.pixel)
        patch = robot.look('head',marks=[point.pixel],crop=box,zoom=3,grid=True)
        return dict(surface_xyz_m=point.center, pixel=point.pixel, source=point.source,
                    rgb=robot.image('head')[v,u].tolist(), head_crop_xyxy=box), patch
    if name in ('goto','goto_pose'):
        angles = {k:args[k] for k in ('pitch','yaw','roll')} if name == 'goto_pose' else {}
        reply = robot.goto(args['arm'], [args['x'],args['y'],args['z']], dry_run=not live, **angles)
    elif name == 'gripper':
        reply = robot.gripper(args['arm'], args['opening'], dry_run=not live)
    else:
        raise ValueError(f'Unknown tool {name}')
    return vars(reply), None


def feedback(name, result):
    """Only observable facts enter model history. Raw receipts stay on the Mac."""
    if 'tool_error' in result:
        if name in MOTIONS:
            return {'outcome':'No motion submitted. Choose a new action.'}
        return {'outcome':'No usable observation. Choose another point or view.'}
    if name in MOTIONS:
        if 'rejected' in result:
            return {'executed':False, 'reached':False}
        if 'receipt' not in result:
            return {'executed':False, 'preview':True}
        return {k:result.get(k) for k in ('executed','reached','opening','holding')}
    return {k:result[k] for k in ('surface_xyz_m','pixel','rgb','head_crop_xyxy') if k in result}


def refresh(robot, log):
    # Retry only the observation, never a previously submitted command.
    while True:
        try:
            robot.refresh()
            return
        except (OSError,subprocess.SubprocessError) as exc:
            log(dict(observation_error=str(exc)))
            time.sleep(2)


def archive_input(folder, turn, body):
    """Keep the exact JPEGs shown to the VLM, including grid and prior crop."""
    view = folder / f'input-{turn}'
    view.mkdir(exist_ok=True)
    names = []
    content = body['messages'][-1]['content']
    for part in content:
        if part['type']=='image_url':
            name = ('head','left','right','crop')[len(names)]
            (view/(name+'.jpg')).write_bytes(base64.b64decode(part['image_url']['url'].split(',',1)[1]))
            names.append(name)
    (view/'prompt.txt').write_text('\n'.join(p['text'] for p in content if p['type']=='text'))
    return names


def loop(robot, task, log, *, live, infer=predict, archive=None):
    # Keep recent text receipts; the model sees only current RGB and the requested crop.
    history = deque(maxlen=24)
    crop = None
    turn = 0
    while True:
        turn += 1
        try:
            body = prompt(robot,task,history,crop)
            inputs = archive_input(archive,turn,body) if archive else []
            log(dict(inference_start=turn,inputs=inputs,sequence=robot.obs['sequence'],
                     head_timestamp=robot.obs.get('head_pair_timestamp_ns'),state=brief_state(robot)))
            calls = predict(body, log) if infer is predict else infer(body)
        except HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise RuntimeError(exc.read(1200).decode(errors='replace')) from exc
            log(dict(inference_error=str(exc)))
            time.sleep(2)
            continue
        except (URLError,TimeoutError,ConnectionError) as exc:
            log(dict(inference_error=str(exc)))
            time.sleep(2)
            continue
        if not calls:
            history.extend([dict(role='assistant',content=''),dict(role='user',content='Call one tool or finish.')])
            continue
        call = calls[0]
        fn = call['function']
        name = fn['name']
        log(dict(tool=name,arguments=fn['arguments'],sequence=robot.obs['sequence'],
                 head_timestamp=robot.obs.get('head_pair_timestamp_ns'),state=brief_state(robot)))
        crop = None
        try:
            args = json.loads(fn['arguments'])
            if name == 'finish':
                log(dict(finish=args))
                return args
            result, crop = invoke(robot,name,args,live=live)
        except (KeyError,TypeError,ValueError,IndexError,cv2.error) as exc:
            result = dict(tool_error=str(exc))
        outcome = feedback(name,result)
        log(dict(result=result, model_feedback=outcome))
        native = result.get('receipt',{}).get('result',{})
        if native.get('code') in ('cancelled','canceled') or native.get('terminal_reason') in ('cancelled','canceled'):
            raise OperatorStop('KSystem cancelled action')
        history.extend([dict(role='assistant',content='',tool_calls=[call]),
                        dict(role='tool',tool_call_id=call['id'],content=json.dumps(outcome))])
        if name in MOTIONS:
            if live:
                refresh(robot,log)
            elif 'request' in result:
                preview = dict(status='preview', tool=name, arguments=args)
                log(dict(preview=preview))
                return preview
        elif 'tool_error' in result:
            refresh(robot,log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task')
    parser.add_argument('--no-record',action='store_true',help='Do not record a camera video for this run.')
    parser.add_argument('--live',action='store_true',help='Send real X1 actions. Default previews the first motion.')
    args = parser.parse_args()
    folder = ROOT.parent/'work/riemann-rua'/datetime.now().strftime('task-%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True)
    print(folder,flush=True)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    recorder = nullcontext() if args.no_record else Recorder(folder)
    with (folder/'events.jsonl').open('w') as stream, recorder:
        def log(event):
            if 'sequence' in event:
                snapshot = folder / str(event['sequence'])
                if not snapshot.exists():
                    snapshot.mkdir()
                    for name, image in robot.images.items():
                        image.save(snapshot / (name+'.png'))
                    np.savez_compressed(snapshot/'head.npz', **robot.depth)
                    (snapshot/'observation.json').write_text(json.dumps(robot.obs))
            line = json.dumps(dict(time=time.time(), **event), ensure_ascii=False)
            print(line,file=stream,flush=True)
            if 'reasoning_delta' not in event and 'inference' not in event:
                print(line[:350],flush=True)
        log(dict(task=args.task, live=args.live,recording=not args.no_record,model=MODEL,
                 pid=os.getpid(),protocol='X1 structured tools',speed_scale=0.5))
        (folder/'policy.json').write_text(json.dumps(dict(system=SYSTEM,tools=TOOLS,history_pairs=12,
            max_tokens=2048,temperature=0),ensure_ascii=False,indent=2))
        try:
            with X1Robot(live=args.live,task=args.task) as robot:
                loop(robot,args.task,log,live=args.live,archive=folder)
        except (OperatorStop,KeyboardInterrupt) as exc:
            log(dict(stopped=str(exc) or 'operator interrupt'))
        except Exception as exc:
            log(dict(error=str(exc)))
            raise
        finally:
            log(dict(ended=True))


if __name__ == '__main__':
    main()
