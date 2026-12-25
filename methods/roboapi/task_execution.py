"""Dual-arm task execution service over isolated KSystem action and stop channels."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
import uuid

from methods.roboapi.backend import (
    DEFAULT_ROBOT_PROFILE_ID,
    Backend,
    NotReady,
    ObservationUnavailable,
    coerce_profile,
    resolve_default_runtime_dir,
)
from methods.roboapi.server import make_server
from methods.roboapi.task_recording import TaskRecorder
from x1_core.profile import RobotProfile
from x1_core.protocol.native import NotExecuted, check_idle
from x1_core.protocol.receipts import (
    ProtectionStop,
    is_cancelled_execution,
    is_planning_not_executed,
    is_stationary,
    validate_dual_arm_resources,
    verify_correlated_result,
)
from x1_core.remote.ssh import SSHControlChannels
from x1_core.services import load_services_config
from x1_core.trajectory.anchor import apply_lookahead_timing
from x1_core.trajectory.planner import DEFAULT_TASK_IK_DOMAIN


@dataclass
class Flight:
    boot: str
    done: threading.Event = field(default_factory=threading.Event)
    accepted: str | None = None
    stop_reason: str | None = None
    cancel_sent: bool = False
    terminal: bool = False


class TaskBackend(Backend):
    """Dual-arm task execution backend with isolated Stop channel and KSystem receipt handling."""

    cancellable_preparation = True

    def __init__(
        self,
        profile: RobotProfile | str | Path | None = None,
        log_dir: str | Path | None = None,
        *,
        session_store_path: str | Path | None = None,
        ik_domain: str = DEFAULT_TASK_IK_DOMAIN,
    ) -> None:
        super().__init__(
            profile,
            log_dir,
            session_store_path=session_store_path,
            ik_domain=ik_domain,
        )
        self.ik_domain = ik_domain
        self.control_error: str | None = None
        self.last_stop_error: str | None = None
        self.recorder: TaskRecorder | None = None

    def start_feeds(self) -> None:
        try:
            self.controls = SSHControlChannels(
                self.profile,
                session_store=self.session_store,
            )
        except Exception as exc:
            self.control_error = str(exc)
        super().start_feeds()

    @property
    def motion_enabled(self) -> bool:
        return bool(
            self.controls is not None
            and self.controls.action.healthy
            and self.controls.stop.healthy
            and not (self.last_stop_error or self.stopping)
        )

    def info(self) -> dict[str, Any]:
        d = super().info()
        policy = self.profile.gripper_command_policy
        d.update(
            mode="task-execution",
            motion_enabled=self.motion_enabled,
            stop_behavior="cancel_motion_and_hold_powered",
            ik_domain=self.ik_domain,
            motion_active=self.active is not None,
            stop_pending=self.stopping,
            control_channels=self.controls.diagnostics() if self.controls is not None else None,
            control_connection_error=self.control_error,
            stop_error=self.last_stop_error,
            recording=self.recorder.status if self.recorder is not None else {"state": "disabled"},
            gripper_command={"mode": policy.mode, "open_threshold": policy.open_threshold},
        )
        try:
            self.camera_frames()
            d["camera_error"] = None
        except NotReady as exc:
            d["camera_error"] = str(exc)
        d["observation_ready"] = d["control_state"] == "started" and not d["camera_error"]
        return d

    def call_native(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        stop: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self.controls is None:
            raise NotReady(self.control_error or "Persistent control channels not initialized")
        return self.controls.request(method, params, stop=stop, **kwargs)

    def ready_to_move(self, *, cameras: bool = True) -> dict[str, Any]:
        with self.lock:
            if self.last_stop_error:
                raise NotReady("Stop must be confirmed: " + self.last_stop_error)
            if self.active is not None or self.stopping:
                raise NotReady("Motion or Stop in progress")
            if not self.motion_enabled:
                raise NotReady(self.control_error or "Persistent action/Stop connection unavailable")
            d = self.current()
        status = d["status"]
        try:
            if (
                status.get("actions") or status.get("actions_truncated") or status.get("total_actions")
            ) and not d["robot_info"]["controller_running"]:
                fresh = self.call_native("get_status", timeout=3.0)
                if fresh["server_boot_id"] != d["server_boot_id"]:
                    raise NotReady("Controller boot changed")
                status = fresh["data"]
            check_idle(status, d["robot_info"], expected_motor_count=self.profile.motor_count)
        except RuntimeError as exc:
            raise NotReady(str(exc)) from exc
        if cameras:
            self.camera_frames()
        return d

    def ora_observation(self) -> dict[str, Any]:
        with self.lock:
            if self.active is not None or self.stopping:
                raise NotReady("Wait for the current action to finish")
            obs = self.observe()
            d = self.current()
            return {
                "observation": obs,
                "robot_info": d["robot_info"],
                "machine_id": self.profile.machine_id,
                "calibration_id": self.calibration_id,
                "motion_enabled": self.motion_enabled,
            }

    def prepare_actions(self, body: Mapping[str, Any]) -> dict[str, Any]:
        epoch = self.epoch
        ora = "_ora_speed" in body
        try:
            d = self.ready_to_move()
        except ObservationUnavailable as exc:
            if ora and self.state is not None:
                return {"epoch": epoch, "boot": self.state[0]["server_boot_id"], "observation_error": str(exc)}
            raise

        payload = dict(body)
        speed = float(payload.pop("_ora_speed", 1.0)) if ora else 1.0
        chunk = self.planner.build_chunk(payload, d["robot_info"])
        if ora:
            apply_lookahead_timing(chunk, self.profile, speed)
            chunk["source"] = "ora"
        chunk.update(
            server_boot_id=d["server_boot_id"],
            calibration_id=self.calibration_id,
            created_at=time.time(),
            official_action_arrays=payload,
        )
        dest = self.log_dir / ("chunk-" + uuid.uuid4().hex[:12] + ".json")
        dest.write_text(json.dumps(chunk, indent=2), encoding="utf-8")
        self.log({"event": "task_chunk_prepared", "path": str(dest), "rows": chunk["rows"], "arms": chunk["arms"]})
        return {
            "method": "execute_manipulation",
            "params": chunk["native_request"],
            "boot": d["server_boot_id"],
            "rows": chunk["rows"],
            "epoch": epoch,
            "chunk": dest.stem,
        }

    def prepare_lifecycle(self, op: str) -> dict[str, Any]:
        if op == "stop":
            return {}
        if op != "start":
            raise NotReady("Use KSystem Host explicitly for whole-body Home")
        epoch = self.epoch
        self.ready_to_move(cameras=False)
        return {"lifecycle": "start", "epoch": epoch}

    def _interrupted(self, reason: str, detail: str | None = None) -> dict[str, Any]:
        rec: dict[str, Any] = {"event": "not_executed", "reason": reason, "executed_steps": 0}
        out: dict[str, Any] = {"status": "interrupted", "executed_steps": 0, "reason": reason}
        if detail is not None:
            rec["detail"] = detail
            out["detail"] = detail
        self.log(rec)
        return out

    def _cancel_if_accepted(self, flight: Flight) -> None:
        with self.lock:
            if (
                self.active is not flight
                or not flight.stop_reason
                or flight.accepted is None
                or flight.cancel_sent
                or flight.terminal
            ):
                return
            flight.cancel_sent = True
        self.call_native(
            "cancel",
            {"reason": flight.stop_reason, "arm_id": None},
            stop=True,
            write=True,
            expected_boot=flight.boot,
            timeout=2.0,
        )

    def cancel_owned(self, reason: str) -> None:
        with self.lock:
            flight = self.active
            if not flight:
                return
            flight.stop_reason = reason
        self._cancel_if_accepted(flight)

    def execute(self, prepared: Mapping[str, Any], stopping: bool = False) -> dict[str, Any]:
        with self.lock:
            if self.epoch != prepared["epoch"] or self.stopping:
                return self._interrupted("Superseded by Stop")
            if self.active is not None or not self.motion_enabled:
                return self._interrupted("Control unavailable before dispatch")
            if prepared.get("lifecycle") == "start":
                return {"status": "completed"}
            if "observation_error" in prepared:
                return self._interrupted("observation_unavailable", prepared["observation_error"])
            flight = Flight(prepared["boot"])
            self.active = flight

        def accepted(event: dict[str, Any]) -> None:
            with self.lock:
                flight.accepted = event["action_id"]
            self._cancel_if_accepted(flight)
            self.log(dict(event, chunk=prepared.get("chunk")))

        try:
            message = self.call_native(
                "execute_manipulation",
                prepared["params"],
                write=True,
                expected_boot=flight.boot,
                on_accepted=accepted,
                timeout=90.0,
            )
            final = message["data"]
            result = verify_correlated_result(flight.accepted, flight.boot, final)
            with self.lock:
                flight.terminal = True
            self.log({"result": final, "chunk": prepared.get("chunk")})
            if is_planning_not_executed(result):
                return self._interrupted(str(result["code"]))
            if is_cancelled_execution(result, requested=bool(flight.stop_reason)):
                self.log(
                    {
                        "event": "native_cancelled",
                        "action_id": flight.accepted,
                        "chunk": prepared.get("chunk"),
                        "executed_steps": None,
                    }
                )
                return {
                    "status": "interrupted",
                    "reason": "native_cancelled",
                    "server_boot_id": flight.boot,
                    "action_id": flight.accepted,
                    "error": "Cancelled during execution; partial row count unknown",
                }
            if type(result.get("status")) is not int or result.get("status") != 0:
                raise RuntimeError(
                    f"Native action {flight.accepted}: {result.get('code')} ({result.get('stage')})"
                )
            contacts = self.validate_native_result(result)
            if contacts:
                detail = f"{', '.join(contacts)} / force_threshold_reached"
                self.log(
                    {
                        "event": "force_stop_settled",
                        "chunk": prepared.get("chunk"),
                        "action_id": flight.accepted,
                        "resources": contacts,
                        "executed_steps": None,
                    }
                )
                receipt: dict[str, Any] = {"status": "interrupted", "error": detail}
                if not flight.stop_reason:
                    receipt["completion_policy"] = result["completion_policy"]
                return receipt
            return {"status": "completed", "executed_steps": prepared["rows"]}
        except NotExecuted as exc:
            return self._interrupted(str(exc))
        except ProtectionStop as exc:
            self.log({"event": "protection_stop", "error": str(exc), "chunk": prepared.get("chunk")})
            return {"status": "interrupted", "error": str(exc)}
        except Exception as exc:
            try:
                self.cancel_owned("x1_roboapi_action_error")
            except Exception as cancel_error:
                self.log({"cancel_error": str(cancel_error)})
            self.log({"error": str(exc), "chunk": prepared.get("chunk")})
            return {"status": "interrupted", "error": str(exc)}
        finally:
            with self.lock:
                self.active = None
                flight.done.set()

    def validate_native_result(self, result: Mapping[str, Any]) -> list[str]:
        return validate_dual_arm_resources(result, self.log)

    def stop(self) -> dict[str, Any]:
        self.begin_stop()
        return self.finish_stop()

    def begin_stop(self) -> None:
        with self.lock:
            if self.stopping:
                raise NotReady("Stop in progress")
            self.stopping = True
            self.epoch += 1
            if self.active is not None:
                self.active.stop_reason = "roboapi_task_stop"

    def _confirm_idle(self, boot: str | None, deadline: float) -> None:
        while time.monotonic() < deadline:
            status = self.call_native("get_status", stop=True, timeout=1.0)
            state = self.call_native("get_robot_info", stop=True, timeout=1.0)
            boot = boot or status.get("server_boot_id")
            if (
                not boot
                or status.get("server_boot_id") != boot
                or state.get("server_boot_id") != boot
            ):
                raise NotReady("Stop not confirmed: controller identity changed or missing")
            if is_stationary(status["data"], state["data"], expected_motor_count=self.profile.motor_count):
                return
            time.sleep(0.05)
        raise NotReady("Fresh idle queue and stationary arms not confirmed")

    def finish_stop(self) -> dict[str, Any]:
        deadline = time.monotonic() + 2.2
        with self.lock:
            flight = self.active
        try:
            if flight is not None:
                self.cancel_owned("roboapi_task_stop")
                if not flight.done.wait(2.0):
                    raise NotReady("Motion terminal receipt pending; confirm Stop again")
            self._confirm_idle(flight.boot if flight is not None else None, deadline)
            self.last_stop_error = None
            return {
                "status": "stopped",
                "scope": "motion_cancelled_powered_hold",
                "motors_disabled": False,
            }
        except Exception as exc:
            self.last_stop_error = str(exc) or "Stop not confirmed"
            raise
        finally:
            with self.lock:
                self.stopping = False


def main(argv: list[str] | None = None) -> None:
    services = load_services_config()
    default_runtime = resolve_default_runtime_dir(services)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", "--config", dest="robot", default=DEFAULT_ROBOT_PROFILE_ID)
    p.add_argument("--port", type=int, default=services.roboapi_client_port)
    p.add_argument("--runtime-dir", type=Path, default=default_runtime)
    p.add_argument("--log-dir", type=Path, default=None)
    p.add_argument("--recordings-dir", type=Path, default=None)
    p.add_argument("--camera-fps", type=float, default=None)
    p.add_argument("--no-recordings", action="store_true")
    p.add_argument("--live", action="store_true", help="Enable live motion dispatch on HTTP endpoints")
    args = p.parse_args(argv)
    if args.camera_fps is not None and not (0.0 < args.camera_fps <= 60.0):
        p.error("Invalid camera FPS")

    runtime_dir = args.runtime_dir.expanduser().resolve()
    log_dir = (args.log_dir if args.log_dir is not None else (runtime_dir / "execution")).expanduser().resolve()
    recordings_dir = (
        args.recordings_dir if args.recordings_dir is not None else (runtime_dir / "recordings")
    ).expanduser().resolve()

    profile = coerce_profile(args.robot, camera_fps=args.camera_fps)
    backend = TaskBackend(
        profile,
        log_dir,
        session_store_path=runtime_dir / "native-sessions.json",
    )
    server = make_server(backend, args.port, allow_motion=args.live)
    backend.start_feeds()
    if not args.no_recordings:
        recorder = TaskRecorder(backend, runtime_dir / "console" / "tasks", recordings_dir)
        try:
            recorder.start()
            backend.recorder = recorder
        except (OSError, RuntimeError) as exc:
            print(f"Recording unavailable: {exc}", file=sys.stderr, flush=True)
    print(f"Task adapter listening on 127.0.0.1:{server.server_port}; live={args.live}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        if backend.active is not None:
            backend.stop()
    finally:
        server.server_close()
        backend.close()
        if backend.recorder is not None:
            backend.recorder.close()


if __name__ == "__main__":
    main()
