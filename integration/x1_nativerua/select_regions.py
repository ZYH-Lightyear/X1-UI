"""Test visual selection by candidate ID instead of absolute pixel regression."""
import json
import argparse
import random
from replay import MODEL, RUN, URL, sample, x1, stream_calls

def select(frame, shuffle):
    robot = sample(RUN/frame)
    regions = x1.image_hints(robot.image('head'))
    if shuffle:
        random.Random(int(frame)).shuffle(regions)
    field = dict(type='integer', enum=list(range(len(regions))))
    tool = x1.tool('choose', 'Return the two candidate IDs, not pixel coordinates.',
                   dict(red=field, blue=field), ['red','blue'])
    text = ('Which regions are the small red cube and the small blue cube? Ignore the cup. '
            'Use the region ID based on RGB and box size. Regions: ' +
            json.dumps([dict(id=i, **r) for i,r in enumerate(regions)]))
    body = dict(model=MODEL, tools=[tool], tool_choice='required', parallel_tool_calls=False,
                temperature=0, max_tokens=2048, chat_template_kwargs={'enable_thinking':True},
                messages=[dict(role='user', content=x1.picture(text,robot.images['head']))])
    stats = {}
    def emit(row):
        if 'inference' in row:
            stats.update({k:v for k,v in row['inference'].items() if k not in ('reasoning','content')})
    
    calls = stream_calls(URL, body, emit)
    row = dict(frame=frame, shuffled=shuffle, model=MODEL, stats=stats, calls=calls, regions=regions)
    if calls:
        for color, index in json.loads(calls[0]['function']['arguments']).items():
            pixel = regions[index]['pixel']
            point = robot.measure(('head',tuple(pixel)))
            row[color] = dict(index=index,pixel=pixel,surface_xyz_m=point.center)
    print(json.dumps(row), flush=True)

if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--all-shuffled', action='store_true')
    opts = cli.parse_args()
    if opts.all_shuffled:
        for folder in sorted(RUN.iterdir()):
            if folder.is_dir() and folder.name.isdecimal():
                select(folder.name, True)
    else:
        select('7925611', False)
