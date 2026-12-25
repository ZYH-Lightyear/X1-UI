"""Check actual vLLM request bodies, not just source files. No model or robot access."""
from pathlib import Path
from hashlib import sha256
import base64
import json
import sys

EXPECTED={
    'x1-v4':'07974c1df576ab85234e8b832b633ad548f5e2eed735cf97f1a10cf138c77e6b',
    'x1-v3':'5621d41a0b80fa7c43d33baeecfb8ce90a8f19e2a837c84c0b50b24c34e5cda5',
    'robodojo':'53d8f65e174e172212a8194682c480a6dc23f56304c14a1b26963c0bf4da062b',
    'x1-v1':'169b57c9acee7b9376de9d2a0b79e30598b74c4fd3779da049aa2e5053ae61b7',
    'x1-v2':'f230536f132d60cfcf8b42930bef9a01172ed18496df08ab8f6de0aeade6159d',
}


def verify(run):
    entries=[]
    events=run/'events.jsonl'
    meta={}
    if events.is_file():
        with events.open() as stream:
            meta=json.loads(stream.readline())
    variant=meta.get('prompt_variant','robodojo')
    revision=meta.get('prompt_revision','x1-v1' if variant=='x1' else variant)
    for p in sorted(run.glob('official/*/model/attempt-*/request.raw.json')):
        req=json.loads(p.read_bytes())
        raw=req['messages'][0]['content'].encode()
        names=[tool['function']['name'] for tool in req['tools']]
        digest=sha256(raw).hexdigest()
        idx=int(p.parent.name.split('-')[-1])
        row=dict(attempt=idx,variant=variant,revision=revision,sha256=digest,tools=names,max_tokens=req['max_tokens'],
                 temperature=req['temperature'],model=req['model'])
        row['verified']=(digest==EXPECTED.get(revision) and names==['python','finish'] and
                         req['max_tokens']==24576 and req['temperature']==0)
        entries.append(row)
        if not row['verified']:
            continue
        (run/'official-prompt.md').write_bytes(raw)
        dest=run/f'input-{idx}'
        dest.mkdir(exist_ok=True)
        images=[a['image_url']['url'] for m in req['messages'] if isinstance(m.get('content'),list)
                for a in m['content'] if a['type']=='image_url']
        for i,url in enumerate(images,1):
            if url.startswith('data:image/jpeg;base64,'):
                (dest/f'{i}.jpg').write_bytes(base64.b64decode(url.split(',',1)[1]))
    (run/'audit.json').write_text(json.dumps(entries,indent=2))
    return entries


if __name__=='__main__':
    records=verify(Path(sys.argv[1]))
    print(json.dumps(records,indent=2))
    sys.exit(0 if records and all(r['verified'] for r in records) else 1)
