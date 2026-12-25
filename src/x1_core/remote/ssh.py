"""Zero-install SSH transport, 0600 session persistence, feeds, and RGB-D capture.

Bundles pure-stdlib ``wire.py``, ``native.py``, and ``onboard_worker.py`` via
``importlib.resources`` so zero files are installed onto the robot's filesystem
and zero fragile relative paths exist in workstation code.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import importlib.resources
import io
import json
from pathlib import Path
import queue
import shlex
import subprocess
import threading
import time
from typing import Any
import zlib

import numpy as np
from PIL import Image

from x1_core.profile import RobotProfile


class NotExecuted(RuntimeError):
    """Proves no native KSystem action was accepted; the control channel stays valid."""


class SessionStore:
    """Thread-safe 0600 session handle store bound to a single ``machine_id``."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self._lock = threading.Lock()

    def load(self, expected_machine_id: str, role: str) -> dict[str, str] | None:
        with self._lock:
            if not self.path.exists():
                return None
            record = json.loads(self.path.read_text(encoding="utf-8"))
            if record.get("machine_id") != expected_machine_id:
                raise RuntimeError("Session store belongs to another machine")
            session = record.get("sessions", {}).get(role)
            if not isinstance(session, dict):
                return None
            return {
                "client_session_id": str(session["client_session_id"]),
                "server_boot_id": str(session["server_boot_id"]),
            }

    def save(
        self,
        machine_id: str,
        role: str,
        server_boot_id: str,
        client_session_id: str | None,
    ) -> None:
        if not client_session_id:
            return
        with self._lock:
            if self.path.exists():
                record = json.loads(self.path.read_text(encoding="utf-8"))
                if record.get("machine_id") != machine_id:
                    raise RuntimeError("Session store belongs to another machine")
            else:
                record = {"machine_id": machine_id, "sessions": {}}
            value = {
                "server_boot_id": server_boot_id,
                "client_session_id": client_session_id,
            }
            if record["sessions"].get(role) == value:
                return
            record["sessions"][role] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(".tmp")
            temp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            temp.chmod(0o600)
            temp.replace(self.path)


def _read_bundled_sources() -> tuple[str, str, str]:
    pkg = importlib.resources.files("x1_core")
    wire_src = pkg.joinpath("protocol", "wire.py").read_text(encoding="utf-8")
    native_src = pkg.joinpath("protocol", "native.py").read_text(encoding="utf-8")
    worker_src = pkg.joinpath("remote", "onboard_worker.py").read_text(encoding="utf-8")
    return wire_src, native_src, worker_src


def build_in_memory_worker_python(worker_argv: Sequence[str]) -> str:
    """Bundle wire, native, and onboard_worker into a compressed one-liner for ``python3 -u -c``."""
    wire_src, native_src, worker_src = _read_bundled_sources()
    lines = [
        "import sys, types",
        "pkg = types.ModuleType('x1_core'); pkg.__path__ = []; sys.modules['x1_core'] = pkg",
        "proto = types.ModuleType('x1_core.protocol'); proto.__path__ = []; sys.modules['x1_core.protocol'] = proto",
    ]
    for short_name, full_name, text in (
        ("wire", "x1_core.protocol.wire", wire_src),
        ("native", "x1_core.protocol.native", native_src),
    ):
        lines.append(
            f"m = types.ModuleType({full_name!r}); "
            f"sys.modules[{full_name!r}] = m; sys.modules[{short_name!r}] = m; "
            f"exec({text!r}, m.__dict__)"
        )
    lines.append(f"sys.argv = {list(worker_argv)!r}")
    lines.append(
        f"w = types.ModuleType('__main__'); w.__name__ = '__main__'; exec({worker_src!r}, w.__dict__)"
    )
    source = "\n".join(lines)
    payload = base64.b64encode(zlib.compress(source.encode("utf-8"))).decode("ascii")
    return f"import base64,zlib;exec(zlib.decompress(base64.b64decode({payload!r})))"


def build_ssh_base_argv(profile: RobotProfile) -> list[str]:
    """Build the SSH invocation prefix from ``profile.ssh`` without remote command."""
    ssh = profile.ssh
    argv = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={ssh.connect_timeout_s}",
        "-o",
        f"ServerAliveInterval={ssh.server_alive_interval_s}",
        "-o",
        f"ServerAliveCountMax={ssh.server_alive_count_max}",
    ]
    if ssh.socket:
        argv.extend(["-S", ssh.socket])
    argv.append(ssh.host)
    return argv


def build_worker_ssh_command(
    profile: RobotProfile,
    mode: str,
    *,
    pairs: Mapping[str, int] | None = None,
    hand: bool = False,
    allow_write: bool = False,
    channel: str | None = None,
    allowed_variants: Sequence[str] | None = None,
    camera_width: int | None = None,
    camera_fps: float | None = None,
    head_pair_id: int | None = None,
    session_store: SessionStore | None = None,
    resume_state: bool = True,
) -> list[str]:
    """Construct the full ``ssh ... python3 -u -c ...`` argv for an onboard worker mode."""
    ctrl = profile.controller
    cams = profile.cameras
    worker_args = [
        "x1-worker",
        mode,
        "--host",
        ctrl.loopback_host,
        "--port",
        str(ctrl.manipulation_port),
        "--ws-path",
        ctrl.manipulation_ws_path,
        "--token-path",
        ctrl.token_path,
        "--motor-count",
        str(profile.motor_count),
        "--camera-python-path",
        ctrl.camera_python_path,
        "--warmup-frames",
        str(cams.warmup_frames),
        "--sync-max-delta-ns",
        str(cams.sync_max_delta_ns),
        "--capture-max-age-s",
        str(cams.capture_max_age_s),
    ]
    if pairs is not None:
        worker_args.extend(["--pairs", json.dumps(dict(pairs))])
    if mode == "cameras":
        width = camera_width if camera_width is not None else cams.transport_width
        fps = camera_fps if camera_fps is not None else cams.transport_fps
        worker_args.extend(["--camera-width", str(width), "--camera-fps", str(fps)])
    if mode == "head-rgbd":
        ego_pair = head_pair_id if head_pair_id is not None else cams.pairs["head"]["ego"]
        worker_args.extend(["--head-pair-id", str(ego_pair)])
    if allow_write:
        worker_args.append("--allow-write")
    if channel:
        worker_args.extend(["--channel", channel])
    if allowed_variants is not None:
        worker_args.extend(["--allowed-variants", json.dumps(list(allowed_variants))])

    role = channel if mode == "rpc-stream" else ("state" if mode == "state" else None)
    if role and (role != "state" or resume_state) and session_store is not None:
        saved = session_store.load(profile.machine_id, role)
        if saved is not None:
            worker_args.extend(
                [
                    "--session-id",
                    saved["client_session_id"],
                    "--session-boot",
                    saved["server_boot_id"],
                ]
            )

    code = build_in_memory_worker_python(worker_args)
    remote_cmd = "python3 -u -c " + shlex.quote(code)
    if hand:
        remote_cmd = (
            f"ssh -T -o BatchMode=yes -o ConnectTimeout={profile.ssh.connect_timeout_s} "
            f"{shlex.quote(profile.ssh.handcam_jump_host)} {shlex.quote(remote_cmd)}"
        )
    return [*build_ssh_base_argv(profile), remote_cmd]


class Feed:
    """Line-delimited JSON observation stream over an SSH worker subprocess."""

    def __init__(
        self,
        argv: Sequence[str],
        on_data: Callable[[dict[str, Any]], None],
        on_error: Callable[[str], None],
    ) -> None:
        self.process = subprocess.Popen(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.errors: list[str] = []
        self.stopping = False

        def read_stderr() -> None:
            assert self.process.stderr is not None
            for line in self.process.stderr:
                self.errors.append(line.strip())
                self.errors = self.errors[-8:]

        def read_stdout() -> None:
            assert self.process.stdout is not None
            failure: str | None = None
            try:
                for line in self.process.stdout:
                    if len(line) > 4 * 1024 * 1024:
                        raise RuntimeError("Worker frame too large")
                    value = json.loads(line)
                    if value.get("event") == "error":
                        raise RuntimeError(value["error"])
                    on_data(value)
            except Exception as exc:
                failure = str(exc)
                on_error(failure)
            finally:
                if not self.stopping and failure is None:
                    on_error("Worker exited: " + "; ".join(self.errors))

        self.threads = [
            threading.Thread(target=read_stderr, daemon=True),
            threading.Thread(target=read_stdout, daemon=True),
        ]
        for thread in self.threads:
            thread.start()

    def close(self) -> None:
        self.stopping = True
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


class RPCStream:
    """Serialized, correlated calls over one persistent SSH/native worker; no auto-reconnect."""

    def __init__(
        self,
        profile: RobotProfile | None,
        channel: str,
        *,
        argv: Sequence[str] | None = None,
        session_store: SessionStore | None = None,
        allowed_variants: Sequence[str] | None = None,
        startup_timeout: float = 12.0,
    ) -> None:
        if argv is None and profile is None:
            raise ValueError("Either profile or explicit argv must be supplied to RPCStream")
        self.channel = channel
        self.lock = threading.Lock()
        self.events: queue.Queue[dict[str, Any]] = queue.Queue()
        self.boot: str | None = None
        self.session_id: str | None = None
        self.error: str | None = None
        self.closed = False
        self.sequence = 0
        self.requests_sent = 0
        cmd = (
            list(argv)
            if argv is not None
            else build_worker_ssh_command(
                profile,  # type: ignore[arg-type]
                "rpc-stream",
                allow_write=True,
                channel=channel,
                allowed_variants=allowed_variants,
                session_store=session_store,
            )
        )
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.stderr: list[str] = []

        def drain_stderr() -> None:
            assert self.process.stderr is not None
            for line in self.process.stderr:
                self.stderr.append(line.strip())
                self.stderr = self.stderr[-8:]

        def read_events() -> None:
            assert self.process.stdout is not None
            try:
                for line in self.process.stdout:
                    msg = json.loads(line)
                    if msg.get("event") == "heartbeat":
                        if self.boot and msg.get("server_boot_id") != self.boot:
                            raise RuntimeError("Controller boot changed")
                        continue
                    if msg.get("event") == "error":
                        self.error = msg.get("error", "Worker error")
                    self.events.put(msg)
            except Exception as exc:
                self.error = str(exc)
            finally:
                if not self.closed:
                    self.error = self.error or f"Persistent {channel} channel disconnected"
                self.events.put({"event": "disconnected", "error": self.error or "Channel closed"})

        threading.Thread(target=drain_stderr, daemon=True).start()
        threading.Thread(target=read_events, daemon=True).start()
        try:
            msg = self.events.get(timeout=startup_timeout)
            if msg.get("event") != "ready":
                raise RuntimeError(msg.get("error", "Persistent channel failed to initialize"))
            self.boot = msg["server_boot_id"]
            self.session_id = msg.get("client_session_id")
            if argv is None and profile is not None and session_store is not None and self.boot:
                session_store.save(profile.machine_id, channel, self.boot, self.session_id)
        except BaseException:
            self.close()
            raise

    @property
    def healthy(self) -> bool:
        return bool(
            self.boot and not self.error and not self.closed and self.process.poll() is None
        )

    def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        write: bool = False,
        expected_boot: str | None = None,
        on_accepted: Callable[[dict[str, Any]], None] | None = None,
        timeout: float = 90.0,
        before_dispatch: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if not self.healthy:
                raise RuntimeError(
                    self.error or "Persistent channel unavailable; no reconnect or replay"
                )
            if write and expected_boot != self.boot:
                raise RuntimeError("Controller identity changed before dispatch")
            self.sequence += 1
            ident = str(self.sequence)
            payload: dict[str, Any] = {
                "id": ident,
                "method": method,
                "params": dict(params) if params is not None else {},
                "write": write,
                "expected_boot": expected_boot,
                "timeout": timeout,
            }
            if before_dispatch is not None:
                payload["confirm_dispatch"] = True
            accepted = False
            confirmed = False
            try:
                assert self.process.stdin is not None
                self.process.stdin.write(json.dumps(payload) + "\n")
                self.process.stdin.flush()
                self.requests_sent += 1
                deadline = time.monotonic() + timeout + 5.0
                while True:
                    msg = self.events.get(timeout=max(0.001, deadline - time.monotonic()))
                    if msg.get("event") in ("error", "disconnected"):
                        raise RuntimeError(msg.get("error", "Connection failed"))
                    if msg.get("id") != ident or msg.get("server_boot_id") != self.boot:
                        raise RuntimeError("Uncorrelated persistent RPC response")
                    if msg.get("event") == "not_executed" and not accepted:
                        raise NotExecuted(msg.get("reason", "Not executed"))
                    if msg.get("event") == "preflight_ok":
                        if before_dispatch is None or confirmed or accepted:
                            raise RuntimeError("Unexpected dispatch confirmation")
                        confirmed = True
                        reply = {
                            "id": ident,
                            "boot": self.boot,
                            "commit": bool(before_dispatch()),
                        }
                        self.process.stdin.write(json.dumps(reply) + "\n")
                        self.process.stdin.flush()
                    if msg.get("event") == "accepted":
                        accepted = True
                        if on_accepted is not None:
                            on_accepted(msg)
                    if msg.get("event") == "result":
                        return msg
            except NotExecuted:
                raise
            except Exception as exc:
                self.error = str(exc) or "Persistent RPC timed out; outcome unknown"
                self.close()
                raise RuntimeError(self.error) from exc

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.process.poll() is None:
                try:
                    if self.process.stdin is not None:
                        self.process.stdin.write('{"close":true}\n')
                        self.process.stdin.flush()
                except (OSError, ValueError):
                    pass
                try:
                    self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        finally:
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass


class SSHControlChannels:
    """Paired ``stop`` and ``action`` persistent SSH channels; ``stop`` is reserved first."""

    def __init__(
        self,
        profile: RobotProfile,
        *,
        session_store: SessionStore | None = None,
        allowed_variants: Sequence[str] | None = None,
    ) -> None:
        self.stop = RPCStream(profile, "stop", session_store=session_store)
        try:
            self.action = RPCStream(
                profile,
                "action",
                session_store=session_store,
                allowed_variants=allowed_variants,
            )
            if self.action.boot != self.stop.boot:
                raise RuntimeError("Control channels have different controller boots")
        except BaseException:
            self.stop.close()
            if hasattr(self, "action"):
                self.action.close()
            raise

    def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        stop: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        channel = self.stop if stop or method == "cancel" else self.action
        if kwargs.get("write") and method != "cancel" and not self.stop.healthy:
            raise RuntimeError("Reserved Stop channel unavailable; no action dispatched")
        return channel.request(method, params, **kwargs)

    def diagnostics(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "healthy": ch.healthy,
                "server_boot_id": ch.boot,
                "client_session_id": ch.session_id,
                "requests_sent": ch.requests_sent,
                "error": ch.error,
            }
            for name, ch in (("action", self.action), ("stop", self.stop))
        }

    def close(self) -> None:
        self.action.close()
        self.stop.close()


def rpc_once(
    profile: RobotProfile,
    method: str,
    params: Mapping[str, Any] | None = None,
    *,
    write: bool = False,
    expected_boot: str | None = None,
    on_accepted: Callable[[dict[str, Any]], None] | None = None,
    allowed_variants: Sequence[str] | None = None,
    timeout: float = 90.0,
) -> dict[str, Any]:
    """Execute a single correlated RPC over SSH without maintaining a persistent process."""
    argv = build_worker_ssh_command(
        profile,
        "rpc",
        allow_write=write,
        allowed_variants=allowed_variants,
    )
    proc = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    payload = {
        "method": method,
        "params": dict(params) if params is not None else {},
        "write": write,
        "expected_boot": expected_boot,
        "timeout": timeout,
    }
    errors: list[str] = []
    result: dict[str, Any] | None = None

    def drain_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            errors.append(line.strip())
            if len(errors) > 10:
                errors.pop(0)

    threading.Thread(target=drain_stderr, daemon=True).start()
    timer = threading.Timer(timeout + 12.0, lambda: proc.kill() if proc.poll() is None else None)
    timer.start()
    try:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.close()
        for line in proc.stdout:
            msg = json.loads(line)
            if msg.get("event") == "accepted" and on_accepted is not None:
                on_accepted(msg)
            if msg.get("event") == "error":
                raise RuntimeError(msg["error"])
            if msg.get("event") == "result":
                result = msg
        if proc.wait() != 0 or result is None:
            raise RuntimeError("SSH RPC failed or result unknown: " + "; ".join(errors))
        return result
    finally:
        timer.cancel()
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@dataclass(frozen=True)
class HeadRGBDCapture:
    jpeg_bytes: bytes
    depth_mm: np.ndarray
    pair_timestamp_ns: int
    pair_timestamp_mono_ns: int | None
    sync_delta_ns: int | None
    intrinsics: tuple[float, float, float, float]

    def decode_rgb(self, size_wh: tuple[int, int] | None = None) -> Image.Image:
        with Image.open(io.BytesIO(self.jpeg_bytes)) as img:
            rgb = img.convert("RGB")
            return rgb.resize(size_wh) if size_wh is not None else rgb

    def as_packet_dict(self) -> dict[str, Any]:
        return {
            "jpg": np.frombuffer(self.jpeg_bytes, dtype=np.uint8),
            "mm": self.depth_mm,
            "stamp": np.array(self.pair_timestamp_ns, dtype=np.int64),
            "intrinsics": np.array(self.intrinsics, dtype=np.float64),
        }


def capture_head_rgbd(
    profile: RobotProfile,
    *,
    timeout: float = 25.0,
) -> HeadRGBDCapture:
    """Capture a synchronized head RGB-D frame over zero-install SSH."""
    argv = build_worker_ssh_command(profile, "head-rgbd")
    proc = subprocess.run(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Head RGB-D capture failed: {err}")
    with np.load(io.BytesIO(proc.stdout), allow_pickle=False) as packet:
        jpg_bytes = packet["jpg"].tobytes()
        depth_mm = packet["mm"].copy()
        stamp = int(packet["stamp"])
        mono_stamp = int(packet["mono_stamp"]) if "mono_stamp" in packet.files else None
        sync_delta = int(packet["sync_delta_ns"]) if "sync_delta_ns" in packet.files else None
        intr = tuple(float(x) for x in packet["intrinsics"].tolist())
    if len(intr) != 4:
        raise ValueError("Invalid head depth intrinsics vector")
    return HeadRGBDCapture(
        jpeg_bytes=jpg_bytes,
        depth_mm=depth_mm,
        pair_timestamp_ns=stamp,
        pair_timestamp_mono_ns=mono_stamp,
        sync_delta_ns=sync_delta,
        intrinsics=(intr[0], intr[1], intr[2], intr[3]),
    )
