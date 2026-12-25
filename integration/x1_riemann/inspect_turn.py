"""Continue a recorded look request with the original frame. No code execution or robot connection."""
import argparse
import ast
import base64
import io
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from PIL import Image
from robot import X1Robot


def read_call(msg):
    call, = msg["tool_calls"]
    fn = call["function"]
    if fn["name"] != "python":
        raise ValueError(fn["name"])
    code = json.loads(fn["arguments"])["code"]
    print("Proposed:", repr(code))
    nodes = ast.parse(code).body
    if len(nodes) != 1 or not isinstance(nodes[0], (ast.Expr, ast.Assign)):
        raise ValueError("Expected a single robot.look or robot.find call")
    expr = nodes[0].value
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == 'print':
        expr, = expr.args
    if not (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
            and isinstance(expr.func.value, ast.Name) and expr.func.value.id == "robot"):
        raise ValueError("Expected a single robot method")
    return expr.func.attr, [ast.literal_eval(a) for a in expr.args], {
        k.arg:ast.literal_eval(k.value) for k in expr.keywords}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--continue-look", action="store_true", help="Send saved head frame to local H20 tunnel")
    ap.add_argument('--grid', action='store_true', help='Overlay original pixel axes on tool images')
    args = ap.parse_args()
    folder = args.folder
    load = lambda name: json.loads((folder/name).read_text())
    body = load("request.json")
    msg = load('reply.json')['response']['choices'][0]['message']
    settings = folder/'inspect.json'
    if settings.exists() and load('inspect.json')['grid'] != args.grid:
        raise ValueError('Use the same grid option when replaying this run')
    if args.continue_look:
        settings.write_text(json.dumps(dict(grid=args.grid)))
    packet = None
    if (folder/'head.npz').exists():
        import numpy as np
        with np.load(folder/'head.npz', allow_pickle=False) as raw:
            packet = dict(raw)
    robot = X1Robot(sample=({name: Image.open(folder/(name+'.png')) for name in
                            ('head','left_wrist','right_wrist')},load("observation.json"),packet))
    for turn in range(2, 9):
        try:
            op, a, kw = read_call(msg)
        except (ValueError, SyntaxError, KeyError, TypeError) as exc:
            raise SystemExit(f"Unsupported model output ({exc}). Raw reply saved. No code executed.") from None
        if op != 'look' or turn == 8:
            break
        if (a or [kw.get('cams')]) != ['head'] or set(kw)-{'cams','crop','zoom','marks','grid'}:
            raise ValueError('Expected a head image request')
        if args.grid:
            kw['grid'] = True
            kw.setdefault('zoom', 3 if 'crop' in kw else 2)
        pic = robot.look(*a, **kw)
        pic.save(folder / f'picture{turn-1}.png')
        buf = io.BytesIO()
        pic.save(buf, format='PNG')
        url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
        label = f'Picture {turn-1} head, size {pic.size}, original pixel bounds {kw.get("crop", (0,0,448,252))}'
        body['messages'].extend([dict(role='assistant',content=msg['content'] or '',tool_calls=msg['tool_calls']),
            dict(role='tool',tool_call_id=msg['tool_calls'][0]['id'],content=label),
            dict(role='user',content=[dict(type='text',text=label+(' Grid labels are in original image pixels. Use them directly.' if kw.get('grid') else '')+'. Now return only robot.find("head", at=(x,y)) with the requested object center in original full frame pixels, x=0..447, y=0..251.'),
            dict(type='image_url', image_url={'url':url})])])
        path = folder / f'reply{turn}.json'
        if path.exists():
            msg = load(path.name)['response']['choices'][0]['message']
            continue
        if not args.continue_look:
            return
        req = Request("http://127.0.0.1:18380/v1/chat/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type":"application/json"})
        start = time.monotonic()
        with urlopen(req, timeout=300) as response:
            result = json.load(response)
        elapsed = time.monotonic()-start
        path.write_text(json.dumps(dict(elapsed_s=elapsed,response=result), indent=2))
        print("seconds",round(elapsed,2))
        msg = result['choices'][0]['message']
    if op == 'find':
        cam = a[0] if a else kw['cam']
        x,y = kw['at']
        region = robot.find(cam, at=(x,y))[0]
        print("seed RGB", robot.image(cam)[round(y),round(x)], "region box", region.box, "pixels", region.area)
        print("region centroid", region.centroid)
        if cam == 'head' and robot.depth is not None:
            point = robot.measure(region)
            print("surface in world frame (m)", point.center)
            (folder/'surface.json').write_text(json.dumps(vars(point), indent=2))
        robot.look(cam,marks=[(x,y)]).save(folder/'location.png')


if __name__ == '__main__':
    main()
