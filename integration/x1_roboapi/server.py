#!/usr/bin/env python3
"""Loopback Robot Client for the unmodified official RoboAPI dual-console."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.parse import urlsplit
from backend import Backend, NotReady


def make_server(backend, port=18766, allow_motion=False):
    slot = threading.Lock()
    admission = threading.Lock()
    stopping = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def send(self, code, obj):
            raw = json.dumps(obj, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def trusted(self):
            return self.headers.get("Host") in (
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            ) and not self.headers.get("Origin")

        def reject(self, reason):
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
            return self.send(409, {"error": str(reason)})

        def do_GET(self):
            if not self.trusted():
                return self.send(403, {"error": "Loopback requests only; browser Origin not accepted"})
            try:
                if self.path == "/v1/info":
                    d = backend.info()
                    d["motion_enabled"] = allow_motion and getattr(backend, "motion_enabled", True)
                    return self.send(200, d)
                if self.path == "/v1/observation":
                    return self.send(200, backend.observe())
                if self.path == "/v1/ora/observation" and hasattr(backend, "ora_observation"):
                    return self.send(200, backend.ora_observation())
                if self.path == "/v1/diagnostics":
                    return self.send(200, backend.diagnostics())
                return self.send(404, {"error": "Not found"})
            except (NotReady, ValueError, KeyError) as e:
                self.reject(e)

        def do_POST(self):
            if not self.trusted():
                return self.send(403, {"error": "Loopback requests only"})
            if self.path not in {"/v1/actions", "/v1/start", "/v1/home", "/v1/stop"}:
                return self.send(404, {"error": "Not found"})
            # Enforced before admission and before any device mutation.
            if not allow_motion:
                self.close_connection = True
                return self.send(
                    423, {"error": "Motion locked pending user approval for commissioning. No command sent."}
                )
            try:
                size = int(self.headers.get("Content-Length", "-1"))
                if self.headers.get("Transfer-Encoding") or not 0 < size <= 1024 * 1024:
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

                def prepare():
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
            except (ValueError, KeyError, TypeError, NotReady, OSError) as e:
                return self.reject(e)
            if is_stop:
                return self.confirm_stop(parallel)
            # Admission headers precede execution. Whitespace heartbeats keep the
            # official streaming HTTP client alive while KSystem retimes a path.
            done = threading.Event()
            output = {}

            def run():
                try:
                    output.update(backend.execute(prepared))
                except Exception as e:
                    output.update(status="interrupted", error=str(e))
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
                self.wfile.write(json.dumps(output, allow_nan=False).encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                backend.log({"error": "HTTP peer disconnected while action result pending"})
                if not done.is_set():
                    backend.latch_unknown("HTTP peer disconnected during admitted motion")
                    try:
                        backend.cancel_owned("x1_roboapi_http_disconnect")
                    except Exception as e:
                        backend.log({"cancel_error": str(e)})

        def confirm_stop(self, parallel):
            # Do not strand the SDK waiting for its 3 s HTTP timeout. A slow
            # confirmation continues behind the admission gate, never as success.
            done = threading.Event()
            reply = {}

            def confirm():
                try:
                    result = backend.finish_stop() if parallel else backend.stop()
                    if result.get("status") != "stopped":
                        raise RuntimeError(result.get("error", "Stop not confirmed"))
                    reply.update(result)
                except Exception as exc:
                    reply.update(error=str(exc), stop_confirmed=False)
                    backend.log(dict(event="stop_http_failure", **reply))
                finally:
                    stopping.clear()
                    done.set()

            if parallel:
                threading.Thread(target=confirm, daemon=True).start()
                if not done.wait(2.5):
                    return self.send(503, {"error": "Stop confirmation pending", "stop_confirmed": False})
            else:
                confirm()
            return self.send(200 if reply.get("status") == "stopped" else 503, reply)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    p.add_argument("--port", type=int, default=18766)
    p.add_argument("--allow-motion", action="store_true")
    p.add_argument("--log-dir", default=str(Path(__file__).with_name("runtime")))
    p.add_argument(
        "--no-connect",
        action="store_true",
        help="Start HTTP service without SSH workers; observations remain unavailable",
    )
    a = p.parse_args()
    config = json.loads(Path(a.config).read_text())
    from settings import validate

    validate(config, allow_motion=a.allow_motion)
    backend = Backend(config, a.log_dir)
    server = make_server(backend, a.port, a.allow_motion)
    if a.no_connect:
        backend.errors["connection"] = "Workers not started (--no-connect); live observations unavailable"
    else:
        backend.start_feeds()
    print(
        f"X1 Robot Client http://127.0.0.1:{server.server_port}; motion_enabled={a.allow_motion}", flush=True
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
