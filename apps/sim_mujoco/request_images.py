"""Model request image extraction and upstream episode record watcher."""

from __future__ import annotations

import base64
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import threading
from typing import Any


def collect(path: Path, sent: set[str]) -> dict[str, Any]:
    req = json.loads(path.read_bytes())
    keys: list[str] = []
    payload: dict[str, str] = {}
    for message in req["messages"]:
        parts = message["content"]
        if not isinstance(parts, list):
            continue
        for part in parts:
            if part.get("type") != "image_url":
                continue
            prefix, sep, b64 = part["image_url"]["url"].partition(",")
            ext = {
                "data:image/jpeg;base64": "jpg",
                "data:image/png;base64": "png",
            }.get(prefix)
            if not ext or not sep:
                raise ValueError("Unsupported model image encoding")
            key = f"{hashlib.sha256(b64.encode('ascii')).hexdigest()}.{ext}"
            keys.append(key)
            if key not in sent:
                payload[key] = b64
                sent.add(key)
    return {
        "turn": int(path.parent.name.split("-")[-1]),
        "images": keys,
        "payload": payload,
    }


def save(run: Path, event: dict[str, Any]) -> None:
    folder = run / "model-images"
    folder.mkdir(exist_ok=True)
    for key, content in event["payload"].items():
        digest = hashlib.sha256(content.encode("ascii")).hexdigest()
        if key not in (f"{digest}.jpg", f"{digest}.png"):
            raise ValueError("Image digest mismatch")
        (folder / key).write_bytes(base64.b64decode(content, validate=True))
    path = folder / f"{int(event['turn']):06d}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(event["images"]), encoding="utf-8")
    tmp.replace(path)


def index_requests(run: Path) -> None:
    sent: set[str] = set()
    for request in sorted(
        (run / "official").glob("*/model/attempt-*/request.raw.json")
    ):
        save(run, collect(request, sent))


def watch_upstream_results(
    folder: Path,
    done: threading.Event,
    emit: Callable[[dict[str, Any]], None],
) -> None:
    """Tail upstream ``results/*/model/attempt-*`` and ``cells.jsonl`` records."""
    seen: set[tuple[Any, ...]] = set()
    while True:
        final = done.is_set()
        for attempt in sorted(folder.glob("results/*/model/attempt-*")):
            idx = int(attempt.name.split("-")[-1])
            req_file = attempt / "request.raw.json"
            if (idx, "start") not in seen and req_file.exists():
                emit({"inference_start": idx, "time": req_file.stat().st_mtime})
                seen.add((idx, "start"))
            http_file = attempt / "http.json"
            if (idx, "reply") in seen or not http_file.exists():
                continue
            http = json.loads(http_file.read_text(encoding="utf-8"))
            now = http_file.stat().st_mtime
            if http["status"] != 200:
                emit({"inference_error": f"HTTP {http['status']}", "time": now})
            else:
                response = json.loads(
                    (attempt / "response.raw.json").read_text(encoding="utf-8")
                )
                choice = response["choices"][0]
                msg = choice["message"]
                usage = response.get("usage") or {}
                n_tok = usage.get("completion_tokens")
                duration = http["seconds"]
                emit(
                    {
                        "time": now,
                        "inference": {
                            "seconds": duration,
                            "output_tps": n_tok / duration if n_tok else None,
                            "input_tokens": usage.get("prompt_tokens"),
                            "output_tokens": n_tok,
                            "reasoning_tokens": (
                                usage.get("completion_tokens_details") or {}
                            ).get("reasoning_tokens"),
                            "reasoning": msg.get("reasoning")
                            or msg.get("reasoning_content")
                            or "",
                            "content": msg.get("content"),
                            "finish": choice.get("finish_reason"),
                        },
                    }
                )
                for call in msg.get("tool_calls") or []:
                    fn = call["function"]
                    emit(
                        {
                            "time": now,
                            "tool": fn["name"],
                            "arguments": fn["arguments"],
                        }
                    )
            seen.add((idx, "reply"))
        for cell_file in folder.glob("results/*/cells.jsonl"):
            for line in cell_file.read_text(encoding="utf-8").splitlines(keepends=True):
                if not line.endswith("\n"):
                    continue
                cell = json.loads(line)
                key = ("cell", cell["cell"])
                if key in seen:
                    continue
                emit({"result": {"cell": cell}})
                seen.add(key)
        if final:
            break
        done.wait(0.4)


if __name__ == "__main__":
    import sys

    index_requests(Path(sys.argv[1]))
