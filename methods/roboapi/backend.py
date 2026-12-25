"""X1 RoboAPI backend: live observations, KSystem trajectory conversion, and execution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import json
from pathlib import Path
import threading
import time
from typing import Any

from x1_core.kinematics.grippers import ARM_NAMES, GripperMapper
from x1_core.kinematics.transforms import FrameMapper
from x1_core.profile import RobotProfile, load_profile
from x1_core.protocol.native import check_idle
from x1_core.remote.ssh import (
    Feed,
    SSHControlChannels,
    SessionStore,
    build_worker_ssh_command,
    rpc_once,
)
from x1_core.services import ServiceConfig, load_services_config
from x1_core.trajectory.planner import (
    DEFAULT_TASK_IK_DOMAIN,
    DualTrajectoryPlanner,
    compute_calibration_id,
)


DEFAULT_ROBOT_PROFILE_ID = "x1_106_v2"


class NotReady(RuntimeError):
    """Robot Client cannot currently satisfy an observation or motion request."""


class ObservationUnavailable(NotReady):
    """A new camera or telemetry sample can resolve this transient read failure."""


def resolve_default_runtime_dir(services: ServiceConfig | None = None) -> Path:
    """Resolve the default gitignored runtime directory ``<repo>/data/roboapi/runtime``."""
    cfg = services if services is not None else load_services_config()
    return cfg.resolve_data_subdir("roboapi", "runtime")


def coerce_profile(
    profile_or_id: RobotProfile | str | Path | None = None,
    *,
    camera_width: int | None = None,
    camera_fps: float | None = None,
) -> RobotProfile:
    """Coerce a ``RobotProfile``, profile ID, or JSON file path into a ``RobotProfile``."""
    if isinstance(profile_or_id, RobotProfile):
        prof = profile_or_id
    else:
        target = DEFAULT_ROBOT_PROFILE_ID if profile_or_id is None else profile_or_id
        prof = load_profile(target)
    if camera_width is not None or camera_fps is not None:
        cams = replace(
            prof.cameras,
            transport_width=camera_width if camera_width is not None else prof.cameras.transport_width,
            transport_fps=camera_fps if camera_fps is not None else prof.cameras.transport_fps,
        )
        prof = replace(prof, cameras=cams)
    return prof


class Backend:
    """Profile-driven X1 Robot Client backend."""

    def __init__(
        self,
        profile: RobotProfile | str | Path | None = None,
        log_dir: str | Path | None = None,
        *,
        session_store_path: str | Path | None = None,
        ik_domain: str = DEFAULT_TASK_IK_DOMAIN,
    ) -> None:
        self.profile = coerce_profile(profile)
        self.log_dir = (
            Path(log_dir).expanduser().resolve()
            if log_dir is not None
            else resolve_default_runtime_dir()
        )
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.session_store = SessionStore(
            Path(session_store_path).expanduser().resolve()
            if session_store_path is not None
            else (self.log_dir / "native-sessions.json")
        )
        self.lock = threading.RLock()
        self.feeds: list[Feed] = []
        self.state: tuple[dict[str, Any], float] | None = None
        self.images: dict[str, tuple[dict[str, Any], float]] = {}
        self.errors: dict[str, str] = {}
        self.last_seq: Any = None
        self.seq_changed_at: float = 0.0
        self.active: Any = None
        self.epoch: int = 0
        self.stopping: bool = False
        self.controls: SSHControlChannels | Any = None
        self._state_binding: tuple[str, str | None] | None = None
        self._feeds_closed = threading.Event()
        self.frame_maps = {side: FrameMapper(self.profile.arms[side]) for side in ARM_NAMES}
        self.grippers = {side: GripperMapper(self.profile.grippers[side]) for side in ARM_NAMES}
        self.calibration_id = compute_calibration_id(self.profile)
        self.planner = DualTrajectoryPlanner(self.profile, ik_domain=ik_domain)

    def start_feeds(self) -> None:
        specs = [
            ("state", "state", None, False),
            ("head", "cameras", self.profile.cameras.pairs["head"], False),
            ("hands", "cameras", self.profile.cameras.pairs["hands"], True),
        ]
        for name, mode, pairs, hand in specs:

            def on_error(message: str, stream_name: str = name) -> None:
                with self.lock:
                    self.errors[stream_name] = message

            argv = build_worker_ssh_command(
                self.profile,
                mode,
                pairs=pairs,
                hand=hand,
                session_store=self.session_store,
            )
            self.feeds.append(Feed(argv, self.update, on_error))

        threading.Thread(target=self._watch_state, daemon=True).start()

    def _watch_state(self) -> None:
        failures = 0
        while not self._feeds_closed.wait(1.0):
            feed = self.feeds[0]
            if feed.process.poll() is None and feed.threads[1].is_alive():
                if time.monotonic() - self.seq_changed_at < 1.0:
                    failures = 0
                continue
            feed.close()
            for thread in feed.threads:
                thread.join(timeout=1.0)
            if self._feeds_closed.wait(min(30, 2 ** min(failures, 5))):
                return
            failures += 1

            def on_error(message: str) -> None:
                with self.lock:
                    self.errors["state"] = message

            try:
                with self.lock:
                    if self._feeds_closed.is_set():
                        return
                    resume = failures == 1 and "session_expired" not in self.errors.get("state", "")
                    argv = build_worker_ssh_command(
                        self.profile,
                        "state",
                        session_store=self.session_store,
                        resume_state=resume,
                    )
                    self.feeds[0] = Feed(argv, self.update, on_error)
            except (OSError, ValueError, RuntimeError) as exc:
                on_error(str(exc))

    def update(self, data: dict[str, Any]) -> None:
        now = time.monotonic()
        with self.lock:
            if data.get("kind") == "state":
                if (
                    data["machine_id"] != self.profile.machine_id
                    or data["model_name"] != self.profile.model_name
                ):
                    self.state = None
                    self.errors["state"] = "Unexpected physical machine or model"
                    return
                expected = self.profile.expected_model_digest
                if expected and data.get("model_digest") != expected:
                    self.state = None
                    self.errors["state"] = "Controller model digest changed; recheck geometry"
                    return
                seq = data["robot_info"]["sensor_sequence"]
                if seq != self.last_seq:
                    self.last_seq = seq
                    self.seq_changed_at = now
                self.state = (data, now)
                self.errors.pop("state", None)
                binding = (data["server_boot_id"], data.get("client_session_id"))
                if binding[1] and binding != self._state_binding:
                    self.session_store.save(
                        self.profile.machine_id,
                        "state",
                        binding[0],
                        binding[1],
                    )
                    self._state_binding = binding
            elif data.get("kind") == "camera":
                self.images[data["name"]] = (data, now)
                self.errors.pop("head" if data["name"] == "ego" else "hands", None)

    def current(self) -> dict[str, Any]:
        with self.lock:
            if self.state is None:
                raise NotReady("No live state: " + str(self.errors))
            data, received = self.state
            now = time.monotonic()
            max_age = self.profile.cameras.state_max_age_s
            if now - received > max_age or now - self.seq_changed_at > max_age:
                raise ObservationUnavailable("Controller state is stale")
            info = data["robot_info"]
            source_age = (data["robot_monotonic_ns"] - int(info["sample_timestamp_ns"])) / 1e9
            if not (0.0 <= source_age < max_age) or info.get("sensor_stale", True):
                raise NotReady("Controller sample is stale or clock association changed")
            return data

    def is_started(self, data: Mapping[str, Any]) -> bool:
        info = data["robot_info"]
        valid = info.get("motor_angles_valid", [])
        return (
            bool(data["status"].get("controller_available", False))
            and len(valid) == self.profile.motor_count
            and all(valid)
            and len(info.get("arms", [])) == 2
            and all(
                not a.get("disabled", True) and not a.get("faulted", True)
                for a in info["arms"]
            )
        )

    def info(self) -> dict[str, Any]:
        try:
            d = self.current()
            started = self.is_started(d)
            error: str | None = None
            boot: str | None = d["server_boot_id"]
        except NotReady as exc:
            started = False
            error = str(exc)
            boot = None
        with self.lock:
            return {
                "calibration_id": self.calibration_id,
                "control_state": "started" if started else "stopped",
                "machine_id": self.profile.machine_id,
                "server_boot_id": boot,
                "backend": "ksystem",
                "motion_enabled": False,
                "error": error,
                "source_errors": dict(self.errors),
            }

    def camera_frames(self) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
        with self.lock:
            now = time.monotonic()
            images: dict[str, str] = {}
            capture: dict[str, dict[str, Any]] = {}
            receives: list[float] = []
            max_cam_age = self.profile.cameras.camera_max_age_s
            max_skew = self.profile.cameras.max_observation_skew_s
            for name in ("ego", "left", "right"):
                if name not in self.images:
                    raise ObservationUnavailable("Waiting for camera " + name)
                frame, received = self.images[name]
                age = now - received + frame["source_age_s"]
                if age > max_cam_age:
                    raise ObservationUnavailable(f"Stale camera {name} ({age:.3f}s)")
                images["camera_" + name] = frame["image"]
                receives.append(received - frame["source_age_s"])
                capture[name] = {k: v for k, v in frame.items() if k not in ("image", "kind")}
            skew = max(receives) - min(receives)
            if skew > max_skew:
                raise ObservationUnavailable(f"Camera capture estimates too far apart ({skew:.3f}s)")
            return images, capture

    def observe(self) -> dict[str, Any]:
        with self.lock:
            d = self.current()
            if not self.is_started(d):
                raise NotReady("Controller is not started")
            images, capture = self.camera_frames()
            state: list[float] = []
            for idx, side in enumerate(ARM_NAMES):
                arm = d["robot_info"]["arms"][idx]
                state.extend(self.frame_maps[side].observe(arm["ee_xquat_in_base"]))
                state.append(self.grippers[side].observe(arm["gripper_angle"]))
            return {
                "state_eepose": state,
                **images,
                "x1_metadata": {
                    "captures": capture,
                    "sensor_sequence": d["robot_info"]["sensor_sequence"],
                    "server_boot_id": d["server_boot_id"],
                    "hardware_synchronized": False,
                },
            }

    def diagnostics(self) -> dict[str, Any]:
        d = self.current()
        return {
            "server_boot_id": d["server_boot_id"],
            "status": d["status"],
            "robot_info": d["robot_info"],
            "adapter": self.info(),
        }

    def ready_to_move(self, *, cameras: bool = True) -> dict[str, Any]:
        data = self.current()
        try:
            check_idle(
                data["status"],
                data["robot_info"],
                expected_motor_count=self.profile.motor_count,
            )
        except RuntimeError as exc:
            raise NotReady(str(exc)) from exc
        if cameras:
            self.camera_frames()
        return data

    def prepare_actions(self, body: Mapping[str, Any]) -> dict[str, Any]:
        data = self.ready_to_move()
        chunk = self.planner.build_chunk(body, data["robot_info"])
        return {
            "method": "execute_manipulation",
            "params": chunk["native_request"],
            "boot": data["server_boot_id"],
            "rows": chunk["rows"],
            "epoch": self.epoch,
        }

    def prepare_lifecycle(self, op: str) -> dict[str, Any]:
        data = self.current()
        configured = self.profile.lifecycle.get(op)
        if not configured:
            raise NotReady(f"{op} lifecycle is not configured")
        if op == "home":
            self.ready_to_move()
        return {
            "lifecycle": op,
            "commands": configured,
            "boot": data["server_boot_id"],
            "rows": None,
            "epoch": self.epoch,
        }

    def log(self, record: Mapping[str, Any]) -> None:
        with (self.log_dir / "execution.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time_unix": time.time(), **record}, allow_nan=False) + "\n")

    def cancel_owned(self, reason: str) -> Any:
        with self.lock:
            active = self.active
            if active is None:
                return None
            active["stop_requested"].set()
        return self.call_native(
            "cancel",
            {"reason": reason, "arm_id": None},
            stop=True,
            write=True,
            expected_boot=active["boot"],
            timeout=5.0,
        )

    def call_native(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        stop: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self.controls is not None:
            return self.controls.request(method, params, stop=stop, **kwargs)
        return rpc_once(self.profile, method, params, **kwargs)

    def stop(self) -> dict[str, Any]:
        with self.lock:
            self.stopping = True
            self.epoch += 1
            active = self.active
        try:
            if active:
                self.cancel_owned("x1_roboapi_operator_stop")
                active["done"].wait(10.0)
            return {"status": "stopped"}
        finally:
            with self.lock:
                self.stopping = False

    def execute(self, prepared: Mapping[str, Any], stopping: bool = False) -> dict[str, Any]:
        active: dict[str, Any] = {
            "boot": prepared["boot"],
            "accepted": None,
            "done": threading.Event(),
            "stop_requested": threading.Event(),
        }
        with self.lock:
            if prepared["epoch"] != self.epoch or (self.stopping and not stopping):
                return {
                    "status": "interrupted",
                    "executed_steps": 0,
                    "error": "Superseded by Stop before native dispatch",
                }
            if self.active is not None:
                raise NotReady("Another native action is active")
            self.active = active

        def accepted(event: dict[str, Any]) -> None:
            with self.lock:
                active["accepted"] = event["action_id"]
            self.log(event)

        try:
            commands = prepared.get(
                "commands",
                [{"method": prepared.get("method"), "params": prepared.get("params")}],
            )
            for cmd in commands:
                if active["stop_requested"].is_set():
                    raise RuntimeError("Stop requested before next command")
                active["accepted"] = None
                result = self.call_native(
                    cmd["method"],
                    cmd["params"],
                    write=True,
                    expected_boot=prepared["boot"],
                    on_accepted=accepted,
                    timeout=90.0,
                )
                final = result["data"]
                self.log({"result": final})
                if final["result"].get("status") != 0:
                    raise RuntimeError("Controller action did not complete: " + json.dumps(final["result"]))
                self.validate_native_result(final["result"])
            out: dict[str, Any] = {"status": "completed"}
            if prepared["rows"] is not None:
                out["executed_steps"] = prepared["rows"]
            return out
        except Exception as exc:
            accepted_id = active.get("accepted")
            if accepted_id is not None and not active["stop_requested"].is_set():
                try:
                    self.cancel_owned("x1_roboapi_action_error")
                except Exception as cancel_error:
                    self.log({"cancel_error": str(cancel_error)})
            self.log({"error": str(exc), "executed_steps": None})
            return {"status": "interrupted", "error": str(exc)}
        finally:
            with self.lock:
                self.active = None
                active["done"].set()

    def close(self) -> None:
        with self.lock:
            self._feeds_closed.set()
        if self.controls is not None:
            self.controls.close()
        for feed in self.feeds:
            feed.close()

    def validate_native_result(self, result: Mapping[str, Any]) -> Any:
        return None
