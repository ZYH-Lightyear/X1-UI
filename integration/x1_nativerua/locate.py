"""RGB-only, optional X1 color-region hints. Score centers against the first stored X1 frame."""
import argparse
import json
from math import hypot

from replay import MODEL, RUN, URL, sample, stream_calls, x1

# Image region centroids from the initial frame (not sent to the model).
CENTERS = {'red': (200, 68), 'blue': (160, 59)}


def main(grid, baseline, hints):
    model, url = (x1.MODEL, x1.URL) if baseline else (MODEL, URL)
    robot = sample(RUN/'7925611')
    tool = x1.tool('locate', 'Report both cube centers in original head pixels.',
                   {k:dict(type='object', properties=x1.PIXEL, required=['x','y'],
                           additionalProperties=False) for k in CENTERS}, list(CENTERS))
    instruction = ('Locate the small RED cube and the small BLUE cube on the table. '
                   'Ignore the large blue cup. Report the pixel center of each cube, '
                   'x from 0 to 447, y from 0 to 251. Top left is (0,0).')
    if grid:
        instruction += ' Use the coordinate labels on the grid. Spacing is 40 original pixels.'
    if hints:
        instruction += ' Head color regions: ' + json.dumps(x1.image_hints(robot.image('head')))
    image = robot.look('head',grid=True,zoom=2) if grid else robot.images['head']
    content = x1.picture(instruction, image)
    body = dict(model=model, tools=[tool], tool_choice='required', parallel_tool_calls=False,
                temperature=0, max_tokens=2048, chat_template_kwargs={'enable_thinking': True},
                messages=[dict(role='user', content=content)])
    stats = {}
    def emit(row):
        if 'inference' in row:
            stats.update({k:v for k,v in row['inference'].items() if k not in ('reasoning','content')})
    calls = stream_calls(url, body, emit)
    row = dict(model=model, grid=grid, hints=hints, stats=stats, calls=calls)
    if calls:
        args = json.loads(calls[0]['function']['arguments'])
        for color, (cx,cy) in CENTERS.items():
            u,v = args[color]['x'],args[color]['y']
            point = dict(pixel=[u,v], reference=[cx,cy], pixel_error=round(hypot(u-cx,v-cy), 2))
            if 0 <= u < 448 and 0 <= v < 252:
                point['rgb'] = robot.image('head')[v,u].tolist()
                try:
                    point['surface_xyz_m'] = robot.measure(('head', (u,v))).center
                except ValueError as exc:
                    point['missing_depth'] = str(exc)
            row[color] = point
    print(json.dumps(row), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--grid',action='store_true')
    cli.add_argument('--baseline', action='store_true', help='Use Riemann-RUA-27B on port 18380')
    cli.add_argument('--hints', action='store_true', help='Include all X1 color areas, unlabeled')
    opts = cli.parse_args()
    main(opts.grid, opts.baseline, opts.hints)
