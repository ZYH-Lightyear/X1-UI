"""Read-only telemetry export from upstream Records. No inference API calls."""
from pathlib import Path
import json
import time


def read(path):
    return json.loads(path.read_text())


def watch(folder, done, emit):
    seen=set()
    while True:
        final=done.is_set()
        for attempt in sorted(folder.glob('results/*/model/attempt-*')):
            idx=int(attempt.name.split('-')[-1])
            if (idx,'start') not in seen and (attempt/'request.raw.json').exists():
                emit(dict(inference_start=idx,time=(attempt/'request.raw.json').stat().st_mtime))
                seen.add((idx,'start'))
            if (idx,'reply') in seen or not (attempt/'http.json').exists():
                continue
            http=read(attempt/'http.json')
            now=(attempt/'http.json').stat().st_mtime
            if http['status']!=200:
                emit(dict(inference_error='HTTP '+str(http['status']),time=now))
            else:
                response=read(attempt/'response.raw.json')
                choice=response['choices'][0]
                msg=choice['message']
                usage=response.get('usage') or {}
                n=usage.get('completion_tokens')
                duration=http['seconds']
                emit(dict(time=now,inference=dict(seconds=duration,output_tps=n/duration if n else None,
                    input_tokens=usage.get('prompt_tokens'),output_tokens=n,
                    reasoning_tokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),
                    reasoning=msg.get('reasoning') or msg.get('reasoning_content') or '',
                    content=msg.get('content'),finish=choice.get('finish_reason'))))
                for call in msg.get('tool_calls') or []:
                    fn=call['function']
                    emit(dict(time=now,tool=fn['name'],arguments=fn['arguments']))
            seen.add((idx,'reply'))
        for p in folder.glob('results/*/cells.jsonl'):
            for line in p.read_text().splitlines(keepends=True):
                if not line.endswith('\n'):continue
                cell=json.loads(line)
                key=('cell',cell['cell'])
                if key in seen:continue
                emit(dict(result=dict(cell=cell)))
                seen.add(key)
        if final:
            break
        done.wait(.4)


if __name__=='__main__':
    import subprocess,sys,threading
    folder=Path(sys.argv[1])
    done=threading.Event()
    def emit(event):
        print(json.dumps(event,ensure_ascii=False),flush=True)
    t=threading.Thread(target=watch,args=(folder,done,emit))
    t.start()
    try:
        result=subprocess.run([sys.executable,'-Bu',str(Path(__file__).with_name('x1_io.py')),str(folder)],
                              stdout=sys.stderr,stdin=subprocess.DEVNULL)
    finally:
        done.set()
        t.join()
    p=next(folder.glob('results/*/result.json'),None)
    if p:
        data=read(p)
        if data.get('finish'):emit(dict(finish=data['finish']))
        if data.get('errors'):emit(dict(error=str(data['errors'])[:800]))
    if (folder/'intent.json').exists():
        emit(dict(intent=read(folder/'intent.json')))
    sys.exit(result.returncode)
