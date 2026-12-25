"""OpenAI-compatible vLLM streaming client for Riemann-RUA."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
import time
from typing import Any
from urllib.request import Request, urlopen


def stream_calls(
    url: str,
    body: Mapping[str, Any],
    emit: Callable[[dict[str, Any]], None],
    *,
    timeout_s: float = 300.0,
) -> list[dict[str, Any]]:
    payload = dict(body, stream=True, stream_options={"include_usage": True})
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    calls: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    first: float | None = None
    reason = ""
    pending = ""
    text = ""
    finish: str | None = None
    started = flushed = time.perf_counter()

    with urlopen(req, timeout=timeout_s) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            chunk = json.loads(raw)
            if chunk.get("error"):
                raise RuntimeError(str(chunk["error"]))
            if chunk.get("usage"):
                usage = chunk["usage"]
            for item in chunk.get("choices", []):
                delta = item.get("delta", {})
                finish = item.get("finish_reason") or finish
                bit = delta.get("reasoning") or delta.get("reasoning_content") or ""
                pending += bit
                reason += bit
                text += delta.get("content") or ""
                now = time.perf_counter()
                if first is None and (bit or text or delta.get("tool_calls")):
                    first = now
                    emit({"first_delta_s": first - started})
                if pending and now - flushed >= 0.3:
                    emit({"reasoning_delta": pending})
                    pending, flushed = "", now
                for tool in delta.get("tool_calls", []):
                    call = calls.setdefault(
                        int(tool.get("index", 0)),
                        {
                            "type": "function",
                            "id": "",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tool.get("id"):
                        call["id"] = tool["id"]
                    fn = tool.get("function") or {}
                    call["function"]["name"] += fn.get("name") or ""
                    call["function"]["arguments"] += fn.get("arguments") or ""
        else:
            raise ConnectionError("Incomplete inference stream")

    elapsed = time.perf_counter() - started
    n_tok = usage.get("completion_tokens")
    if pending:
        emit({"reasoning_delta": pending})
    emit(
        {
            "inference": {
                "seconds": elapsed,
                "first_delta_s": (first - started) if first is not None else None,
                "output_tps": (n_tok / elapsed) if n_tok else None,
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": n_tok,
                "reasoning_tokens": (
                    usage.get("completion_tokens_details") or {}
                ).get("reasoning_tokens"),
                "finish": finish,
                "reasoning": reason,
                "content": text,
            }
        }
    )
    return list(calls.values()) if finish == "tool_calls" else []
