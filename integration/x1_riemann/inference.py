"""OpenAI-compatible vLLM streaming for the user's Riemann service."""
import json
import time
from urllib.request import Request, urlopen


def stream_calls(url, body, emit):
    payload = dict(body, stream=True, stream_options={'include_usage':True})
    req = Request(url, data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
    calls, usage = {}, {}
    first, reason, pending, text, finish = None, '', '', '', None
    started = flushed = time.perf_counter()
    with urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            raw = line[5:].strip()
            if raw == b'[DONE]':
                break
            chunk = json.loads(raw)
            if chunk.get('error'):
                raise RuntimeError(str(chunk['error']))
            if chunk.get('usage'):
                usage = chunk['usage']
            for item in chunk.get('choices', []):
                delta = item.get('delta', {})
                finish = item.get('finish_reason') or finish
                # These strings come solely from the local, user-hosted model's response.
                bit = delta.get('reasoning') or delta.get('reasoning_content') or ''
                pending += bit
                reason += bit
                text += delta.get('content') or ''
                now = time.perf_counter()
                if first is None and (bit or text or delta.get('tool_calls')):
                    first = now
                    emit(dict(first_delta_s=first-started))
                if pending and now-flushed >= .3:
                    emit(dict(reasoning_delta=pending))
                    pending, flushed = '', now
                for tool in delta.get('tool_calls', []):
                    call = calls.setdefault(tool.get('index',0),
                            dict(type='function',id='',function=dict(name='', arguments='')))
                    if tool.get('id'):
                        call['id'] = tool['id']
                    fn = tool.get('function') or {}
                    call['function']['name'] += fn.get('name') or ''
                    call['function']['arguments'] += fn.get('arguments') or ''
        else:
            raise ConnectionError('Incomplete inference stream')
    elapsed = time.perf_counter()-started
    n = usage.get('completion_tokens')
    if pending:
        emit(dict(reasoning_delta=pending))
    emit(dict(inference=dict(seconds=elapsed,first_delta_s=first-started if first else None,
        output_tps=n/elapsed if n else None, input_tokens=usage.get('prompt_tokens'),
        output_tokens=n,reasoning_tokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),
        finish=finish, reasoning=reason,content=text)))
    return list(calls.values()) if finish=='tool_calls' else []
