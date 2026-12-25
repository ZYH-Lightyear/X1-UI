"""X1 Control Hub loopback web console built on ``x1_core``.

Startup and ``/preview`` read local static fixtures only (zero robot connections).
Connecting opens three isolated KSystem WebSockets (``stop`` reserved first,
``action``, and ``state``) plus independent head/hand SSH ``camera_gst`` feeds.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import secrets
import threading
import time
from typing import Any
from urllib.parse import urlparse

from apps.control_hub import recording
from x1_core.kinematics.grippers import ARM_NAMES, GripperMapper
from x1_core.kinematics.requests import (
    build_cartesian_step_request,
    validate_discrete_step,
)
from x1_core.profile import ENV_ROBOT, RobotProfile, load_profile
from x1_core.remote.channels import (
    ControlChannel,
    StateFeed,
    StateSnapshot,
    read_credentials_over_ssh,
)
from x1_core.remote.ssh import Feed, build_worker_ssh_command
from x1_core.services import load_services_config


HERE = Path(__file__).resolve().parent
DEFAULT_SAMPLE_DIR = HERE / "preview"
DEFAULT_STATIC_DIR = HERE / "static"


def telemetry_from_robot_info(info: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "sequence": str(info["sensor_sequence"]),
        "joints": list(info["motor_angles_rad"]),
        "arms": [
            {
                "pose": list(arm["ee_xquat_in_base"]),
                "jaw": arm["gripper_angle"],
                "grasped": arm.get("grasped"),
                "running": arm.get("running"),
            }
            for arm in info["arms"]
        ],
    }


def preview_payload(sample_dir: Path = DEFAULT_SAMPLE_DIR) -> dict[str, Any]:
    sample = json.loads((sample_dir / "samples.json").read_text(encoding="utf-8"))[0]
    result = telemetry_from_robot_info(sample["info"])
    result.update(
        timestamp=sample["host_time"],
        frames={
            cam: "data:image/jpeg;base64,"
            + base64.b64encode((sample_dir / f"{cam}.jpg").read_bytes()).decode("ascii")
            for cam in ("ego", "left", "right")
        },
    )
    return result


class CameraHub:
    """Lazy, fault-isolated ``camera_gst`` subscriptions on the X1 head and hand boards."""

    def __init__(
        self,
        profile: RobotProfile,
        *,
        camera_width: int = 448,
        camera_fps: float = 1.5,
    ) -> None:
        self.profile = profile
        self.camera_width = int(camera_width)
        self.camera_fps = float(camera_fps)
        self.closed = threading.Event()
        self.lock = threading.Lock()
        self.images: dict[str, tuple[str, float]] = {}
        self.started = False

    def read(self) -> dict[str, dict[str, Any]]:
        with self.lock:
            if not self.started and not self.closed.is_set():
                self.started = True
                for board in ("head", "hands"):
                    threading.Thread(
                        target=self.stream, args=(board,), daemon=True
                    ).start()
            now = time.monotonic()
            return {
                "frames": {k: v[0] for k, v in self.images.items()},
                "ages": {k: now - v[1] for k, v in self.images.items()},
            }

    def update(self, msg: Mapping[str, Any]) -> None:
        with self.lock:
            self.images[str(msg["name"])] = (
                str(msg["image"]),
                time.monotonic() - float(msg["source_age_s"]),
            )

    def stream(self, board: str) -> None:
        pairs = self.profile.cameras.pairs[board]
        while not self.closed.is_set():
            ended = threading.Event()
            try:
                argv = build_worker_ssh_command(
                    self.profile,
                    "cameras",
                    pairs=pairs,
                    hand=(board == "hands"),
                    camera_width=self.camera_width,
                    camera_fps=self.camera_fps,
                )
                feed = Feed(
                    argv,
                    self.update,
                    lambda reason, event=ended: event.set(),
                )
                try:
                    while not self.closed.wait(0.5) and not ended.is_set():
                        pass
                finally:
                    feed.close()
            except (OSError, ValueError) as exc:
                print(
                    "Camera subscription failed:",
                    board,
                    type(exc).__name__,
                    flush=True,
                )
            if self.closed.wait(2.0):
                return
            print("Restarting X1 camera subscription:", board, flush=True)

    def close(self) -> None:
        self.closed.set()


class ControlHubRobot:
    """Single-owner browser session coordinator with isolated stop/action/state channels."""

    def __init__(
        self,
        profile: RobotProfile,
        *,
        credentials_fn: Callable[[RobotProfile], tuple[str, str]] = read_credentials_over_ssh,
        channel_factory: Callable[[str, str, str, RobotProfile], ControlChannel] = ControlChannel,
        state_feed_factory: Callable[[str, str, RobotProfile, str], StateFeed] = StateFeed,
        cameras_factory: Callable[[RobotProfile], CameraHub] = CameraHub,
    ) -> None:
        self.profile = profile
        self.gripper_mappers = {
            side: GripperMapper(profile.grippers[side]) for side in ARM_NAMES
        }
        self._credentials_fn = credentials_fn
        self._channel_factory = channel_factory
        self._state_feed_factory = state_feed_factory
        self._cameras_factory = cameras_factory

        self.lock = threading.RLock()
        self.control = threading.Lock()
        self.connected = False
        self.state: StateFeed | Any = None
        self.cameras: CameraHub | Any = None
        self.action: ControlChannel | Any = None
        self.stop: ControlChannel | Any = None
        self.active: dict[str, Any] | None = None
        self.boot: str | None = None
        self.session: str | None = None
        self.first_read = True

    def connect(self, owner: str | None = None) -> dict[str, str]:
        with self.control:
            if self.connected and owner == self.session and self.session is not None:
                return {"session": self.session}
            if self.connected:
                raise ValueError("Another page is already connected")
            try:
                host, token = self._credentials_fn(self.profile)
                self.stop = self._channel_factory(host, token, "stop", self.profile)
                self.action = self._channel_factory(host, token, "action", self.profile)
                self.boot = self.action.boot
                if self.stop.boot != self.boot:
                    raise RuntimeError("Controller session changed")
                assert self.boot is not None
                self.state = self._state_feed_factory(
                    host, token, self.profile, self.boot
                )
                if not self.action.healthy or not self.stop.healthy:
                    raise RuntimeError("Controller session changed")
                self.cameras = self._cameras_factory(self.profile)
                self.session = secrets.token_urlsafe(20)
                self.first_read = True
                self.connected = True
                return {"session": self.session}
            except BaseException:
                self.close()
                raise

    def close(self) -> None:
        with self.lock:
            self.connected = False
            self.session = None
        for worker in (self.cameras, self.state, self.action, self.stop):
            if worker is not None:
                worker.close()
        self.cameras = self.state = self.action = self.stop = self.boot = None

    def monitor(self) -> dict[str, Any]:
        with self.lock:
            if not self.connected or self.session is None:
                raise ValueError("No active X1 connection")
            data = self.read(self.session)
            cameras = self.cameras
        return dict(data, **cameras.read())

    def video(self, session: str | None) -> dict[str, Any]:
        with self.lock:
            self.check(session)
            cameras = self.cameras
        return cameras.read()

    def check(self, session: str | None) -> None:
        if not self.connected or session != self.session:
            raise ValueError("Reconnect to X1")

    def read(self, session: str | None) -> dict[str, Any]:
        with self.lock:
            self.check(session)
            snap = self.state.read()
            if isinstance(snap, StateSnapshot):
                info, status, age = snap.robot_info, snap.status, snap.age_s
            else:
                info, status, last = snap
                age = time.monotonic() - float(last)
            if not self.action.healthy or not self.stop.healthy:
                raise RuntimeError("Controller connection changed")
            if age > self.profile.cameras.state_max_age_s or info["sensor_stale"]:
                raise RuntimeError("Waiting for fresh KSystem joint feedback")
            ready = (
                status["controller_available"]
                and not info["controller_running"]
                and not status["actions"]
                and not info.get("body_teach_mode_enabled")
                and all(
                    not (
                        a["disabled"]
                        or a["faulted"]
                        or a["teach_mode_enabled"]
                        or a["running"]
                    )
                    for a in info["arms"]
                )
            )
            if self.first_read:
                self.first_read = False
            return dict(
                telemetry_from_robot_info(info),
                machine_id=self.profile.machine_id,
                model_name=self.profile.model_name,
                age=age,
                ready=bool(ready and not self.active),
                busy=bool(self.active),
            )

    def cancel(self, session: str | None) -> dict[str, str]:
        with self.lock:
            self.check(session)
            op = self.active
            if not op:
                return {"message": "No Control Hub action in progress"}
            op["cancel"] = True
            accepted = op.get("id")
        if accepted:
            self.cancel_sent(op)
        return {"message": "Stop requested"}

    def cancel_sent(self, op: dict[str, Any]) -> None:
        with self.lock:
            if self.active is not op or op.get("sent"):
                return
            op["sent"] = True
            try:
                self.stop.request(
                    "cancel",
                    {"reason": "control_hub_step_stop", "arm_id": op["arm"]},
                    write=True,
                    expected_boot=self.boot,
                    timeout=3.0,
                )
            except BaseException:
                op["sent"] = False
                raise

    def _build_step_request(
        self,
        step_payload: Mapping[str, Any],
        robot_info: Mapping[str, Any],
    ) -> dict[str, Any]:
        side = str(step_payload["arm"])
        return build_cartesian_step_request(
            step_payload,
            robot_info,
            gripper_mapper=self.gripper_mappers[side],
        )

    def step(self, session: str | None, step_payload: Mapping[str, Any]) -> dict[str, Any]:
        validate_discrete_step(step_payload)
        if not self.control.acquire(False):
            raise ValueError("X1 is busy")
        try:
            with self.lock:
                if not self.read(session)["ready"]:
                    raise ValueError("Controller unavailable or busy")
                op: dict[str, Any] = {
                    "arm": int(step_payload["arm"] == "right"),
                    "cancel": False,
                }
                self.active = op

            def accepted(envelope: dict[str, Any]) -> None:
                with self.lock:
                    op["id"] = envelope["action_id"]
                    cancelled = bool(op["cancel"])
                if cancelled:
                    self.cancel_sent(op)

            def permitted() -> bool:
                with self.lock:
                    return bool(
                        self.active is op
                        and not op["cancel"]
                        and self.connected
                        and self.session == session
                        and self.stop.healthy
                    )

            msg = self.action.request(
                "step",
                step_payload,
                write=True,
                expected_boot=self.boot,
                request_builder=self._build_step_request,
                before_dispatch=permitted,
                on_accepted=accepted,
                timeout=90.0,
            )
            final = msg["data"]
            result = final["result"]
            if final["action_id"] != op.get("id") or final["server_boot_id"] != self.boot:
                raise RuntimeError("Unmatched KSystem action receipt")
            problems = [
                r.get("terminal_reason") or r.get("code") or "Interrupted"
                for r in result.get("resources", [])
                if r.get("status")
                or r.get("stopped_by_force")
                or r.get("current_limit_reached")
                or r.get("contact_detected")
                or r.get("target_reached") is False
            ]
            message = (
                " · ".join(problems)
                or result.get("error")
                or result.get("terminal_reason")
                or result["code"]
            )
            return {
                "ok": result["status"] == 0 and not problems,
                "message": message,
                "id": final["action_id"],
            }
        finally:
            with self.lock:
                self.active = None
            self.control.release()


Robot = ControlHubRobot


class ControlHubHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        robot: ControlHubRobot,
        secret: str | None = None,
        static_dir: Path = DEFAULT_STATIC_DIR,
        sample_dir: Path = DEFAULT_SAMPLE_DIR,
        recordings_dir: Path | None = None,
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.robot = robot
        self.secret = secret if secret is not None else secrets.token_urlsafe(32)
        self.static_dir = static_dir
        self.sample_dir = sample_dir
        self.recordings_dir = recordings_dir
        self.bind_host = server_address[0]


class ControlHubHandler(BaseHTTPRequestHandler):
    server: ControlHubHTTPServer

    def log_message(self, *args: Any) -> None:
        pass

    def respond(
        self,
        code: int,
        obj: bytes | Mapping[str, Any],
        mime: str = "application/json",
    ) -> None:
        raw = (
            obj
            if isinstance(obj, bytes)
            else json.dumps(obj, allow_nan=False).encode("utf-8")
        )
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def trusted(self) -> bool:
        return (
            self.headers.get("Host")
            == f"{self.server.bind_host}:{self.server.server_port}"
        )

    def do_GET(self) -> None:
        if not self.trusted():
            self.respond(403, {})
            return
        path = urlparse(self.path).path
        robot = self.server.robot
        try:
            if path == "/preview":
                payload = preview_payload(self.server.sample_dir)
                payload["machine_id"] = robot.profile.machine_id
                payload["model_name"] = robot.profile.model_name
                payload["key"] = self.server.secret
                self.respond(200, payload)
                return
            if path == "/monitor":
                self.respond(200, robot.monitor())
                return
            if path == "/cameras":
                self.respond(200, robot.video(self.headers.get("X-Session")))
                return
            if path == "/state":
                self.respond(200, robot.read(self.headers.get("X-Session")))
                return
            name = "index.html" if path == "/" else path[1:]
            asset = self.server.static_dir / name
            if "/" in name or "\\" in name or not asset.is_file():
                self.respond(404, {})
                return
            mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
            self.respond(200, asset.read_bytes(), mime)
        except Exception as exc:
            self.respond(409, {"error": str(exc)})

    def do_POST(self) -> None:
        host_hdr = self.headers.get("Host", "")
        if (
            not self.trusted()
            or self.headers.get("Origin") != f"http://{host_hdr}"
            or self.headers.get("X-Key") != self.server.secret
        ):
            self.respond(403, {"error": "Local page required"})
            return
        robot = self.server.robot
        path = urlparse(self.path).path
        try:
            length = int(self.headers["Content-Length"])
            if path == "/record/start" and length == 0:
                self.respond(200, recording.create(self.server.recordings_dir))
                return
            if path == "/record/write":
                if not (0 <= length <= recording.MAX_CHUNK):
                    raise ValueError("Invalid video chunk size")
                self.connection.settimeout(15)
                data = self.rfile.read(length)
                if len(data) != length:
                    raise ValueError("Incomplete chunk")
                self.respond(
                    200,
                    recording.save(
                        self.headers["X-Recording"],
                        int(self.headers["X-Offset"]),
                        data,
                        directory=self.server.recordings_dir,
                    ),
                )
                return
            if not (0 < length <= 512):
                raise ValueError("Invalid body")
            obj = json.loads(self.rfile.read(length))
            session = self.headers.get("X-Session")
            if path == "/connect":
                answer: dict[str, Any] = robot.connect(session)
            elif path == "/disconnect":
                if not robot.control.acquire(False):
                    raise ValueError("Wait for motion to finish")
                try:
                    robot.check(session)
                    robot.close()
                    answer = {}
                finally:
                    robot.control.release()
            elif path == "/step":
                answer = robot.step(session, obj)
            elif path == "/stop":
                answer = robot.cancel(session)
            else:
                self.respond(404, {})
                return
            self.respond(200, answer)
        except Exception as exc:
            self.respond(409, {"error": str(exc)[:230]})


def make_server(
    *,
    profile: RobotProfile | str | Path | None = None,
    port: int | None = None,
    host: str | None = None,
    robot: ControlHubRobot | None = None,
    secret: str | None = None,
    static_dir: Path = DEFAULT_STATIC_DIR,
    sample_dir: Path = DEFAULT_SAMPLE_DIR,
    recordings_dir: Path | None = None,
) -> ControlHubHTTPServer:
    services = load_services_config()
    resolved_profile = (
        profile
        if isinstance(profile, RobotProfile)
        else load_profile(
            profile
            if profile is not None
            else os.environ.get(ENV_ROBOT, "x1_311_v3")
        )
    )
    bind_host = host if host is not None else services.local_host
    bind_port = services.control_hub_port if port is None else int(port)
    hub_robot = robot if robot is not None else ControlHubRobot(resolved_profile)
    return ControlHubHTTPServer(
        (bind_host, bind_port),
        ControlHubHandler,
        robot=hub_robot,
        secret=secret,
        static_dir=static_dir,
        sample_dir=sample_dir,
        recordings_dir=recordings_dir,
    )


def main() -> None:
    services = load_services_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot",
        default=os.environ.get(ENV_ROBOT, "x1_311_v3"),
        help="Robot profile ID or JSON path (default: X1_ROBOT or x1_311_v3)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=services.control_hub_port,
        help="Loopback HTTP port (default from configs/services.json)",
    )
    args = parser.parse_args()
    profile = load_profile(args.robot)
    with make_server(profile=profile, port=args.port) as http:
        print(
            f"X1 Control Hub · {profile.profile_id} ({profile.machine_id}) · "
            f"http://{http.bind_host}:{http.server_port}",
            flush=True,
        )
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            http.robot.close()


if __name__ == "__main__":
    main()
