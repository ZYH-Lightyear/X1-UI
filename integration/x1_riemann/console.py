"""Read-only, local viewer for X1 Riemann-RUA episodes. No control channel."""
import json
import mimetypes
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]/'work/riemann-rua'
ID = r'task-\d{8}-\d{6}-\d{6}'
MEDIA = r'(?:cameras\.mp4|latest\.jpg|events\.jsonl|policy\.json|official-prompt\.md|audit\.json|input-\d+/(?:head|left|right|crop|[0-9]+)\.jpg|\d+/(?:head|left_wrist|right_wrist)\.png)'


def read_lines(folder):
    with (folder/'events.jsonl').open() as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue  # The writer may still be flushing the last line.


def episode(folder):
    rows = read_lines(folder)
    meta = next(rows, {})
    video = folder/'video.json'
    meta['video'] = json.loads(video.read_text()) if video.exists() else {}
    meta['policy'] = (folder/'policy.json').is_file()
    steps = []
    step = None
    for e in rows:
        meta['last'] = e.get('time')
        if 'inference_start' in e or ('tool' in e and (not step or 'tool' in step)):
            step = dict(start=e['time'], sequence=e.get('sequence'),state=e.get('state'))
            step['snapshot'] = (folder/str(step['sequence'])/'head.png').is_file()
            step['inputs'] = e.get('inputs',[])
            step['turn'] = e.get('inference_start')
            steps.append(step)
        if 'observation_error' in e:
            meta['warning'] = e['observation_error']
        if 'inference_start' in e:
            meta.pop('warning',None)
        for key in ('error','ended','preview','stopped','finish'):
            if key in e:
                meta[key] = e[key]
        if step is None:
            continue
        cell = (e.get('result') or {}).get('cell')
        if cell and cell.get('turn'):
            # The upstream writer may start the next request before our reader polls cells.
            owner = next((s for s in reversed(steps) if s.get('turn') == cell['turn']), step)
            owner['result'] = e['result']
            owner['returned'] = owner.get('call',owner['start']) + cell.get('seconds',0)
            continue
        if 'reasoning_delta' in e:
            step['text'] = step.get('text','') + e['reasoning_delta']
        if 'inference' in e:
            step.pop('text',None)
        for k in ('inference','first_delta_s','inference_error','tool','arguments','result','model_feedback','finish'):
            if k in e:
                step[k] = e[k]
        if 'tool' in e:
            step['call'] = e['time']
            try:
                step['arguments'] = json.loads(e['arguments'])
            except (TypeError,ValueError):
                pass
        if 'result' in e:
            step['returned'] = e['time']
    meta['active'] = False
    if meta.get('pid') and not meta.get('ended'):
        try:
            os.kill(meta['pid'],0)
            meta['active'] = True
        except ProcessLookupError:
            pass
    if (folder/'audit.json').is_file():
        checks = json.loads((folder/'audit.json').read_text())
        meta['verified'] = bool(checks) and all(c['verified'] for c in checks)
        for row in steps:
            files = (folder/f"input-{row['turn']}").glob('[0-9]*.jpg')
            row['inputs'] = sorted([p.stem for p in files],key=int)
    return dict(meta=meta,steps=steps)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def reply(self, data):
        buf = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(buf)))
        self.end_headers()
        self.wfile.write(buf)

    def file(self, path):
        size = path.stat().st_size
        a,b = 0,size-1
        req = self.headers.get('Range')
        if req:
            match = re.fullmatch(r'bytes=(\d*)-(\d*)',req)
            if not match or not any(match.groups()):
                return self.send_error(416)
            start,end = match.groups()
            if start:
                a = int(start)
                b = min(int(end),b) if end else b
            else:
                a = max(size-int(end),0)
            if a>b:
                return self.send_error(416)
        self.send_response(206 if req else 200)
        if req:
            self.send_header('Content-Range',f'bytes {a}-{b}/{size}')
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Content-Type','text/plain; charset=utf-8' if path.suffix=='.md' else mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        self.send_header('Content-Length',str(b-a+1))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        with path.open('rb') as f:
            f.seek(a)
            while a <= b:
                buf = f.read(min(131072,b-a+1))
                if not buf:
                    break
                self.wfile.write(buf)
                a += len(buf)

    def do_GET(self):
        if self.headers.get('Host') not in ('127.0.0.1:8788','localhost:8788'):
            return self.send_error(403)
        p = urlsplit(self.path).path
        try:
            if p in ('/','/style.css','/app.js'):
                return self.file(HERE/'dashboard'/(p[1:] or 'index.html'))
            if p=='/api/runs':
                runs = []
                for f in sorted(RUNS.glob('task-*/events.jsonl'), reverse=True):
                    if re.fullmatch(ID,f.parent.name) and f.resolve().is_relative_to(RUNS):
                        head = next(read_lines(f.parent),None)
                        if head and head.get('task'):
                            runs.append(dict(id=f.parent.name,task=head['task'],time=head['time'],live=head['live']))
                return self.reply(runs)
            match = re.fullmatch(f'/api/run/({ID})',p)
            if match:
                path = RUNS/match[1]
                if not path.is_symlink():
                    return self.reply(episode(path))
            match = re.fullmatch(f'/media/({ID})/({MEDIA})',p)
            if match:
                path = RUNS/match[1]/match[2]
                if path.resolve().is_relative_to(RUNS):
                    return self.file(path)
        except (ConnectionResetError,BrokenPipeError):
            return
        except FileNotFoundError:
            pass
        self.send_error(404)


if __name__=='__main__':
    print('Riemann RUA · http://127.0.0.1:8788/')
    ThreadingHTTPServer(('127.0.0.1',8788), Handler).serve_forever()
