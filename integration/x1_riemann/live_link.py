"""Mac side of a single H20 episode. One blocking request and one fresh frame per call."""
import base64
import json
import subprocess

from robot import OperatorStop


def dispatch(robot, call, live, log):
    op = call['op']
    if op == 'observe':
        return {}
    if not live:
        raise RuntimeError('Read-only session cannot dispatch motion')
    arm = call['arm']
    log(command=call)
    if op == 'goto':
        p, y, r = call['angles']
        reply = robot.goto(arm, call['xyz'], pitch=p, yaw=y, roll=r, grip=call['grip'])
    elif op == 'gripper':
        reply = robot.gripper(arm, call['opening'])
    else:
        raise ValueError('Unknown X1 operation')
    log(action=dict(id=call['id'], **vars(reply)))
    result = getattr(reply, 'receipt', {}).get('result', {})
    if any(word in str(item.get(k, '')).lower()
           for item in [result, *result.get('resources', [])] for k in ('terminal_reason','stage','code')
           for word in ('cancel','hold_requested','emergency_stop')):
        raise OperatorStop('Controller stopped the action')
    return dict(ok=reply.ok, reached=reply.reached, executed=reply.executed)


def serve(host, cmd, robot, live, capture, seq, log):
    process = subprocess.Popen(['ssh','-T','-o','BatchMode=yes',host,cmd],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, start_new_session=True)
    previous = 0
    checked = False
    try:
        for line in process.stdout:
            event = json.loads(line, parse_constant=lambda _:None)
            if 'x1_rpc' in event:
                call = event['x1_rpc']
                if call['id'] != previous+1:
                    raise RuntimeError('Out-of-order X1 request')
                previous = call['id']
                feedback = dispatch(robot, call, live, log)
                robot.refresh()
                robot.sync_state()
                seq, folder = capture(robot)
                obs = json.loads((folder/'observation.json').read_text())
                files = {f:base64.b64encode((folder/f).read_bytes()).decode('ascii')
                         for f in ['head_mm.npy', *(k+'.png' for k in obs['cameras'])]}
                msg = dict(id=previous, feedback=feedback, obs=obs, files=files)
                process.stdin.write(json.dumps(msg, allow_nan=False)+'\n')
                process.stdin.flush()
                continue
            if 'link' in event:
                link = event['link']
                state = robot.state()
                checked = (previous == link['seq'] == 1 and set(link['cameras']) == set(robot.images)
                           and link['arms'] == {arm:[round(v,4) for v in getattr(state,arm).at]
                                                for arm in ('left','right')})
                log(link=link, verified=checked)
                print('H20 → X1 → H20:', link, flush=True)
                continue
            if 'inference_start' in event:
                event['sequence'] = seq
            if 'tool' in event:
                print('Official tool:', event['tool'], flush=True)
            log(**event)
        if process.wait():
            raise RuntimeError('H20 session failed')
        if not live and not checked:
            raise RuntimeError('Missing read-only X1 acknowledgement')
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stdin.close()
        process.stdout.close()
