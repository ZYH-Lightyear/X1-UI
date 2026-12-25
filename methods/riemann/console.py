"""Read-only local dashboard for Riemann-RUA X1 episodes. Never sends robot commands."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlsplit

from x1_core.services import load_services_config


HERE = Path(__file__).resolve().parent
DASHBOARD_DIR = HERE / "dashboard"
ID_PATTERN = r"task-\d{8}-\d{6}-\d{6}"
MEDIA_PATTERN = (
    r"(?:cameras\.mp4|latest\.jpg|events\.jsonl|policy\.json|official-prompt\.md|"
    r"audit\.json|input-\d+/(?:head|left|right|crop|[0-9]+)\.jpg|"
    r"\d+/(?:head|left_wrist|right_wrist)\.png)"
)


def read_lines(folder: Path) -> Iterator[dict[str, Any]]:
    with (folder / "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def episode(folder: Path) -> dict[str, Any]:
    rows = read_lines(folder)
    meta: dict[str, Any] = next(rows, {})
    video = folder / "video.json"
    meta["video"] = (
        json.loads(video.read_text(encoding="utf-8")) if video.exists() else {}
    )
    meta["policy"] = (folder / "policy.json").is_file()
    steps: list[dict[str, Any]] = []
    step: dict[str, Any] | None = None
    for event in rows:
        meta["last"] = event.get("time")
        if "inference_start" in event or (
            "tool" in event and (not step or "tool" in step)
        ):
            step = {
                "start": event["time"],
                "sequence": event.get("sequence"),
                "state": event.get("state"),
            }
            step["snapshot"] = (
                folder / str(step["sequence"]) / "head.png"
            ).is_file()
            step["inputs"] = event.get("inputs", [])
            step["turn"] = event.get("inference_start")
            steps.append(step)
        if "observation_error" in event:
            meta["warning"] = event["observation_error"]
        if "inference_start" in event:
            meta.pop("warning", None)
        for key in ("error", "ended", "preview", "stopped", "finish"):
            if key in event:
                meta[key] = event[key]
        if step is None:
            continue
        cell = (event.get("result") or {}).get("cell")
        if cell and cell.get("turn"):
            owner = next(
                (s for s in reversed(steps) if s.get("turn") == cell["turn"]),
                step,
            )
            owner["result"] = event["result"]
            owner["returned"] = owner.get("call", owner["start"]) + cell.get(
                "seconds", 0
            )
            continue
        if "reasoning_delta" in event:
            step["text"] = step.get("text", "") + event["reasoning_delta"]
        if "inference" in event:
            step.pop("text", None)
        for key in (
            "inference",
            "first_delta_s",
            "inference_error",
            "tool",
            "arguments",
            "result",
            "model_feedback",
            "finish",
        ):
            if key in event:
                step[key] = event[key]
        if "tool" in event:
            step["call"] = event["time"]
            try:
                step["arguments"] = json.loads(event["arguments"])
            except (TypeError, ValueError):
                pass
        if "result" in event:
            step["returned"] = event["time"]
    meta["active"] = False
    if meta.get("pid") and not meta.get("ended"):
        try:
            os.kill(int(meta["pid"]), 0)
            meta["active"] = True
        except (ProcessLookupError, PermissionError):
            pass
    audit_file = folder / "audit.json"
    if audit_file.is_file():
        checks = json.loads(audit_file.read_text(encoding="utf-8"))
        meta["verified"] = bool(checks) and all(c["verified"] for c in checks)
        for row in steps:
            files = (folder / f"input-{row['turn']}").glob("[0-9]*.jpg")
            row["inputs"] = sorted([p.stem for p in files], key=int)
    return {"meta": meta, "steps": steps}


class RiemannConsoleHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        runs_dir: Path,
        dashboard_dir: Path = DASHBOARD_DIR,
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.runs_dir = runs_dir.resolve()
        self.dashboard_dir = dashboard_dir.resolve()
        self.bind_host = server_address[0]


class RiemannConsoleHandler(BaseHTTPRequestHandler):
    server: RiemannConsoleHTTPServer

    def log_message(self, *args: Any) -> None:
        pass

    def reply(self, data: Any) -> None:
        buf = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(buf)))
        self.end_headers()
        self.wfile.write(buf)

    def serve_file(self, path: Path) -> None:
        size = path.stat().st_size
        a, b = 0, max(0, size - 1)
        req = self.headers.get("Range")
        if req:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", req)
            if not match or not any(match.groups()) or size == 0:
                self.send_error(416)
                return
            start, end = match.groups()
            if start:
                a = int(start)
                b = min(int(end), b) if end else b
            else:
                a = max(size - int(end), 0)
            if a > b:
                self.send_error(416)
                return
        self.send_response(206 if req else 200)
        if req:
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.send_header("Accept-Ranges", "bytes")
        content_type = (
            "text/plain; charset=utf-8"
            if path.suffix == ".md"
            else (mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        )
        content_len = (b - a + 1) if size > 0 else 0
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(content_len))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if size == 0:
            return
        with path.open("rb") as handle:
            handle.seek(a)
            while a <= b:
                buf = handle.read(min(131072, b - a + 1))
                if not buf:
                    break
                self.wfile.write(buf)
                a += len(buf)

    def do_GET(self) -> None:
        port = self.server.server_port
        allowed_hosts = {
            f"{self.server.bind_host}:{port}",
            f"127.0.0.1:{port}",
            f"localhost:{port}",
        }
        if self.headers.get("Host") not in allowed_hosts:
            self.send_error(403)
            return
        p = urlsplit(self.path).path
        runs_dir = self.server.runs_dir
        try:
            if p in ("/", "/style.css", "/app.js"):
                self.serve_file(
                    self.server.dashboard_dir / (p[1:] or "index.html")
                )
                return
            if p == "/api/runs":
                runs: list[dict[str, Any]] = []
                if runs_dir.exists():
                    for f in sorted(
                        runs_dir.glob("task-*/events.jsonl"), reverse=True
                    ):
                        if re.fullmatch(ID_PATTERN, f.parent.name) and f.resolve().is_relative_to(
                            runs_dir
                        ):
                            head = next(read_lines(f.parent), None)
                            if head and head.get("task"):
                                runs.append(
                                    {
                                        "id": f.parent.name,
                                        "task": head["task"],
                                        "time": head["time"],
                                        "live": head["live"],
                                    }
                                )
                self.reply(runs)
                return
            match = re.fullmatch(f"/api/run/({ID_PATTERN})", p)
            if match:
                path = runs_dir / match[1]
                if not path.is_symlink() and path.resolve().is_relative_to(runs_dir):
                    self.reply(episode(path))
                    return
            match = re.fullmatch(f"/media/({ID_PATTERN})/({MEDIA_PATTERN})", p)
            if match:
                path = runs_dir / match[1] / match[2]
                if path.resolve().is_relative_to(runs_dir):
                    self.serve_file(path)
                    return
        except (ConnectionResetError, BrokenPipeError):
            return
        except FileNotFoundError:
            pass
        self.send_error(404)


def make_console_server(
    *,
    runs_dir: Path | None = None,
    port: int | None = None,
    host: str | None = None,
) -> RiemannConsoleHTTPServer:
    services = load_services_config()
    resolved_runs = (
        runs_dir if runs_dir is not None else services.riemann_data_dir
    )
    bind_host = host if host is not None else services.local_host
    bind_port = (
        services.riemann_console_port if port is None else int(port)
    )
    return RiemannConsoleHTTPServer(
        (bind_host, bind_port),
        RiemannConsoleHandler,
        runs_dir=resolved_runs,
    )


def main() -> None:
    services = load_services_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port",
        type=int,
        default=services.riemann_console_port,
        help="Loopback HTTP port (default from configs/services.json)",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=services.riemann_data_dir,
        help="Directory containing task-* episode logs",
    )
    args = parser.parse_args()
    with make_console_server(runs_dir=args.runs_dir, port=args.port) as server:
        print(
            f"Riemann RUA · http://{server.bind_host}:{server.server_port}/",
            flush=True,
        )
        server.serve_forever()


if __name__ == "__main__":
    main()
