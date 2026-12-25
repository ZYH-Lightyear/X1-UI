#!/usr/bin/env python3
"""Loopback Robot Client HTTP server for the official RoboAPI dual-console."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any
from urllib.parse import urlsplit

from methods.roboapi.backend import (
    DEFAULT_ROBOT_PROFILE_ID,
    Backend,
    NotReady,
    coerce_profile,
    resolve_default_runtime_dir,
)
from x1_core.services import load_services_config


def make_server(
    backend: Any,
    port: int = 18766,
    allow_motion: bool = False,
) -> ThreadingHTTPServer:
    """Create a loopback-only ``ThreadingHTTPServer`` enforcing Origin/Host & 423 motion locks."""
    slot = threading.Lock()
    admission = threading.Lock()
    stopping = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def send(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def trusted(self) -> bool:
            return self.headers.get("Host") in (
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            ) and not self.headers.get("Origin")

        def reject(self, reason: BaseException | str) -> None:
            try:
                backend.log(
                    {
                        "event": "request_rejected",
                        "path": urlsplit(self.path).path,
                        "method": self.command,
                        "reason": str(reason)[:400],
                    }
                )
            except OSError:
                pass
            self.send(409, {"error": str(reason)})

        def do_GET(self) -> None:
            if not self.trusted():
                self.send(403, {"error": "Loopback requests only; browser Origin not accepted"})
                return
            try:
                if self.path == "/v1/info":
                    d = backend.info()
                    d["motion_enabled"] = allow_motion and getattr(backend, "motion_enabled", True)
                    self.send(200, d)
                    return
                if self.path == "/v1/observation":
                    self.send(200, backend.observe())
                    return
                if self.path == "/v1/ora/observation" and hasattr(backend, "ora_observation"):
                    self.send(200, backend.ora_observation())
                    return
                if self.path == "/v1/diagnostics":
                    self.send(200, backend.diagnostics())
                    return
                self.send(404, {"error": "Not found"})
            except (NotReady, ValueError, KeyError) as exc:
                self.reject(exc)

        def do_POST(self) -> None:
            if not self.trusted():
                self.send(403, {"error": "Loopback requests only"})
                return
            if self.path not in {"/v1/actions", "/v1/start", "/v1/home", "/v1/stop"}:
                self.send(404, {"error": "Not found"})
                return
            if not allow_motion:
                self.close_connection = True
                self.send(423, {"error": "Motion locked (--allow-motion not set). No command sent."})
                return
            try:
                size = int(self.headers.get("Content-Length", "-1"))
                if self.headers.get("Transfer-Encoding") or not (0 < size <= 1024 * 1024):
                    raise ValueError("Invalid request length")
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    raise ValueError("application/json required")
                body = json.loads(
                    self.rfile.read(size),
                    parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Non-finite JSON")),
                )
                if not isinstance(body, dict):
                    raise ValueError("JSON object required")
                if self.path != "/v1/actions" and body:
                    raise ValueError("Lifecycle body must be empty")
                is_stop = self.path == "/v1/stop"
                parallel = getattr(backend, "cancellable_preparation", False)
                prepared: Any = None
                epoch = 0

                def prepare() -> Any:
                    if self.path == "/v1/actions":
                        return backend.prepare_actions(body)
                    return backend.prepare_lifecycle(self.path.rsplit("/", 1)[1])

                with admission:
                    if stopping.is_set():
                        raise NotReady("Stop is in progress")
                    if is_stop:
                        backend.prepare_lifecycle("stop")
                        if parallel:
                            backend.begin_stop()
                        stopping.set()
                    elif not slot.acquire(blocking=False):
                        raise NotReady("Motion slot occupied")
                    elif parallel:
                        epoch = backend.epoch
                    else:
                        try:
                            prepared = prepare()
                        except Exception:
                            slot.release()
                            raise
                if parallel and not is_stop:
                    try:
                        prepared = prepare()
                        if stopping.is_set() or epoch != backend.epoch or prepared["epoch"] != epoch:
                            raise NotReady("Superseded by Stop during preparation")
                    except Exception:
                        slot.release()
                        raise
            except (ValueError, KeyError, TypeError, NotReady, OSError) as exc:
                self.reject(exc)
                return

            if is_stop:
                self.confirm_stop(parallel)
                return

            done = threading.Event()
            output: dict[str, Any] = {}

            def run() -> None:
                try:
                    output.update(backend.execute(prepared))
                except Exception as exc:
                    output.update(status="interrupted", error=str(exc))
                finally:
                    done.set()
                    slot.release()

            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Connection", "close")
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError):
                slot.release()
                return
            self.close_connection = True
            threading.Thread(target=run, daemon=True).start()
            try:
                while not done.wait(0.5):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                self.wfile.write(json.dumps(output, allow_nan=False).encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                backend.log({"error": "HTTP peer disconnected while action result pending"})
                if not done.is_set():
                    try:
                        backend.cancel_owned("x1_roboapi_http_disconnect")
                    except Exception as exc:
                        backend.log({"cancel_error": str(exc)})

        def confirm_stop(self, parallel: bool) -> None:
            done = threading.Event()
            reply: dict[str, Any] = {}

            def confirm() -> None:
                try:
                    result = backend.finish_stop() if parallel else backend.stop()
                    if result.get("status") != "stopped":
                        raise RuntimeError(result.get("error", "Stop not confirmed"))
                    reply.update(result)
                except Exception as exc:
                    reply.update(error=str(exc), stop_confirmed=False)
                    backend.log({"event": "stop_http_failure", **reply})
                finally:
                    stopping.clear()
                    done.set()

            if parallel:
                threading.Thread(target=confirm, daemon=True).start()
                if not done.wait(2.5):
                    self.send(503, {"error": "Stop confirmation pending", "stop_confirmed": False})
                    return
            else:
                confirm()
            self.send(200 if reply.get("status") == "stopped" else 503, reply)

        def log_message(self, *args: Any) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv: list[str] | None = None) -> None:
    services = load_services_config()
    default_runtime = resolve_default_runtime_dir(services)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", "--config", dest="robot", default=DEFAULT_ROBOT_PROFILE_ID)
    p.add_argument("--port", type=int, default=services.roboapi_client_port)
    p.add_argument("--allow-motion", "--live", dest="allow_motion", action="store_true")
    p.add_argument("--runtime-dir", "--log-dir", dest="runtime_dir", type=Path, default=default_runtime)
    p.add_argument("--no-connect", action="store_true")
    args = p.parse_args(argv)
    profile = coerce_profile(args.robot)
    backend = Backend(profile, args.runtime_dir)
    server = make_server(backend, args.port, args.allow_motion)
    if args.no_connect:
        backend.errors["connection"] = "Workers not started (--no-connect); live observations unavailable"
    else:
        backend.start_feeds()
    print(
        f"X1 Robot Client http://127.0.0.1:{server.server_port}; motion_enabled={args.allow_motion}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        backend.close()


if __name__ == "__main__":
    main()
