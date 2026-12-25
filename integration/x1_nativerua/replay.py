"""NativeRUA smoke and X1 action previews from saved observations only."""
import argparse
import ast
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'x1_riemann'))
import run_task as x1
from inference import stream_calls

MODEL = 'NativeRUA-9B-RoboDojo'
URL = 'http://127.0.0.1:18381/v1/chat/completions'
CAMS = ('head', 'left_wrist', 'right_wrist')
RUN = ROOT / 'work/riemann-rua/task-20261224-202758-502653'


def sample(folder):
    images = {k: Image.open(folder / (k + '.png')).convert('RGB') for k in CAMS}
    obs = json.loads((folder / 'observation.json').read_text())
    with np.load(folder / 'head.npz', allow_pickle=False) as depth:
        return x1.X1Robot(sample=(images, obs, dict(depth)))


def remember(history, call, result):
    history.extend([dict(role='assistant', content='', tool_calls=[call]),
                    dict(role='tool', tool_call_id=call['id'], content=json.dumps(result))])


def prior(events, frame):
    history = deque(maxlen=24)
    for idx, event in enumerate(events):
        if 'tool' in event:
            if str(event['sequence']) == frame:
                return history
            call = dict(id=f'call_{idx}', type='function',
                        function=dict(name=event['tool'], arguments=event['arguments']))
        elif 'model_feedback' in event:
            remember(history, call, event['model_feedback'])
    raise ValueError(f'No such observation in events: {frame}')


def official(robot, task, upstream):
    # Read only the constant schema. No execution of upstream or generated code.
    source = upstream / 'src/nativerua/adapters/robodojo/xpl/session.py'
    tools = next(ast.literal_eval(n.value) for n in ast.parse(source.read_text()).body
                 if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == '_ROBODOJO_TOOLS')
    parts = sorted((upstream / 'prompts/robodojo').glob('*.md'))
    if not parts:
        raise FileNotFoundError('No RoboDojo prompts')
    system = '\n\n'.join(p.read_text().strip() for p in parts if '.' not in p.stem) + '\n'
    lines = ['# Task card', '', f'Instruction (from the benchmark; it is authoritative): {task!r}',
             'Start pose of each arm (the evaluator\'s "origin"; robot.home() returns to it):']
    for arm, s in x1.brief_state(robot).items():
        xyz = ', '.join(f'{v:.3f}' for v in s['at'])
        p,y,r = s['angles']
        lines.append(f"- {arm}: grasp point ({xyz}), pitch {p:.0f} yaw {y:.0f} roll {r:.0f}, gripper {s['opening']:.2f}")
    lines.append(f"Pictures 1-3 below: {', '.join(CAMS)} at the start (native resolution); they stay in the conversation.")
    content = [dict(type='text', text='\n'.join(lines)+'\n')]
    for cam in CAMS:
        content.append(x1.picture(cam, robot.images[cam])[1])
    return dict(model=MODEL, tools=tools, tool_choice='auto', temperature=0, max_tokens=2048,
                messages=[dict(role='system',content=system), dict(role='user',content=content)],
                chat_template_kwargs={'enable_thinking':True})


def replay(options, frame, events, log):
    robot = sample(options.run / frame)
    task = events[0]['task']
    history = prior(events, frame)
    log(dict(frame=frame, mode=options.mode, task=task, history=len(history) if options.mode=='x1' else 0,
             state=x1.brief_state(robot)))
    crop = None
    for turn in range(1, options.turns+1):
        if options.mode == 'official':
            body = official(robot, task, options.upstream)
        else:
            body = x1.prompt(robot, task, history, crop)
            body['model'] = MODEL
            body['messages'][0]['content'] = x1.SYSTEM.replace('Riemann-RUA', 'NativeRUA')
        stats = {}
        def emit(event):
            if 'inference' in event:
                stats.update({k:v for k,v in event['inference'].items() if k not in ('reasoning','content')})
        calls = stream_calls(URL, body, emit)
        log(dict(frame=frame, turn=turn, stats=stats, calls=calls))
        if not calls:
            return
        call = calls[0]
        fn = call['function']
        name, args = fn['name'], json.loads(fn['arguments'])
        if options.mode == 'official':
            if name == 'python':
                tree = ast.parse(args['code'])
                log(dict(frame=frame, syntax='ok', methods=[n.func.attr for n in ast.walk(tree)
                         if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]))
            return
        if name == 'finish':
            return
        result, crop = x1.invoke(robot, name, args, live=False)
        if name in x1.MOTIONS:
            log(dict(frame=frame, preview=name, executed=result['executed'], request=result['request']))
            return
        outcome = x1.feedback(name,result)
        log(dict(frame=frame, observation=outcome))
        remember(history, call, outcome)
    log(dict(frame=frame, status='observation budget exhausted'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, default=RUN)
    cli.add_argument('--upstream', type=Path, default=ROOT/'work/native-rua/upstream')
    cli.add_argument('--mode', choices=['official','x1'], default='x1')
    cli.add_argument('--turns', type=int, default=6)
    cli.add_argument('frames', nargs='*', default=['7925611','7999786','8044233'])
    opts = cli.parse_args()
    events = [json.loads(s) for s in (opts.run/'events.jsonl').read_text().splitlines()]
    for frame in opts.frames:
        replay(opts, frame, events, lambda row: print(json.dumps(row, ensure_ascii=False), flush=True))
