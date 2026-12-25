"""Read-only telemetry export from upstream Riemann-RUA Records."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def watch(
    folder: Path,
    done: threading.Event,
    emit: Callable[[dict[str, Any]], None],
) -> None:
    seen: set[tuple[Any, ...]] = set()
    while True:
        final = done.is_set()
        for attempt in sorted(folder.glob("results/*/model/attempt-*")):
            idx = int(attempt.name.split("-")[-1])
            req_path = attempt / "request.raw.json"
            if (idx, "start") not in seen and req_path.exists():
                emit({"inference_start": idx, "time": req_path.stat().st_mtime})
                seen.add((idx, "start"))
            http_path = attempt / "http.json"
            if (idx, "reply") in seen or not http_path.exists():
                continue
            http = read(http_path)
            now = http_path.stat().st_mtime
            if http["status"] != 200:
                emit({"inference_error": f"HTTP {http['status']}", "time": now})
            else:
                response = read(attempt / "response.raw.json")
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
                            "output_tps": (n_tok / duration) if n_tok else None,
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
        for cells_path in folder.glob("results/*/cells.jsonl"):
            for line in cells_path.read_text(encoding="utf-8").splitlines(
                keepends=True
            ):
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


def main() -> None:
    folder = Path(sys.argv[1])
    done = threading.Event()

    def emit(event: dict[str, Any]) -> None:
        print(json.dumps(event, ensure_ascii=False), flush=True)

    worker = threading.Thread(target=watch, args=(folder, done, emit))
    worker.start()
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-Bu",
                str(Path(__file__).with_name("x1_io.py")),
                str(folder),
            ],
            stdout=sys.stderr,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    finally:
        done.set()
        worker.join()
    res_file = next(folder.glob("results/*/result.json"), None)
    if res_file:
        data = read(res_file)
        if data.get("finish"):
            emit({"finish": data["finish"]})
        if data.get("errors"):
            emit({"error": str(data["errors"])[:800]})
    if (folder / "intent.json").exists():
        emit({"intent": read(folder / "intent.json")})
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
