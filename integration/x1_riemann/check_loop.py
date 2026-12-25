"""Replay-only check. No robot channel, no model calls and no motion."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
from archive.run_task_six_tools import OperatorStop, loop


def call(name, **args):
    return [dict(id='turn', type='function', function=dict(name=name, arguments=json.dumps(args)))]


def main():
    robot = Mock()
    pic = Image.new('RGB', (448,252))
    robot.images = {'head':pic}
    robot.image.return_value = np.asarray(pic)
    robot.look.return_value = pic
    robot.obs = {'sequence':'test'}
    state = SimpleNamespace(at=[0,0,1], angles=[90,0,0], opening=1., holding=False)
    robot.state.return_value = SimpleNamespace(left=state,right=state)
    reject = SimpleNamespace(rejected='target_unreachable', executed=False, request={'private':True})
    failed = SimpleNamespace(executed=True, reached=False, holding=False, opening=1.,
                             receipt={'result':dict(status=1,code='idle_start_changed',error='raw diagnostic')})
    robot.goto.side_effect = [reject, failed]
    choose = call('goto',arm='left',x=0,y=.2,z=1)
    done = call('finish',status='stuck',summary='test')
    infer = Mock(side_effect=[choose, choose, done])
    events = []
    loop(robot, 'test', events.append, live=True, infer=infer)
    assert robot.refresh.call_count == robot.goto.call_count == 2
    assert 'target_unreachable' in str(events) and 'raw diagnostic' in str(events)
    msgs = infer.call_args.args[0]['messages']
    for private in ('target_unreachable', 'idle_start_changed', 'raw diagnostic', 'private'):
        assert private not in str(msgs)
    outcomes = [json.loads(m['content']) for m in msgs if m['role']=='tool']
    assert outcomes == [dict(executed=False,reached=False),
                        dict(executed=True,reached=False,opening=1.,holding=False)]
    for reply, error in [(SimpleNamespace(receipt={'result':{'code':'cancelled'}}), OperatorStop),
                         (TimeoutError('unknown dispatch'), TimeoutError)]:
        robot.goto.side_effect = [reply]
        infer = Mock(side_effect=[choose,done])
        try:
            loop(robot, 'test', events.append, live=True, infer=infer)
        except error:
            assert infer.call_count == 1
        else:
            raise AssertionError('Unexpected replay')
    print('Rejection and failed motion continue with fresh input. Diagnostics local. No replay on cancel/timeout.')


if __name__ == '__main__':
    main()
