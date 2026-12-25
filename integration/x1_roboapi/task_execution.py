"""Official calibrated dual-console -> finite KSystem arm trajectories.

Explicit entry point for authorized task execution. Uses the official saved
calibration, measured arm-base transform, native IK/collision/dynamic planning
and native force protection. Stop cancels motion and retains powered hold;
it never folds an arm through the task workspace or releases motor torque.
"""

import argparse
import copy
import json
import time
import uuid
import sys
from pathlib import Path

import threading
from dataclasses import dataclass, field

from backend import NotReady, ObservationUnavailable
from task_plan import CalibratedBackend, HERE, ROOT, IK_DOMAIN
from transport import ControlChannels, NotExecuted
from server import make_server
from task_recording import TaskRecorder
from task_receipts import (
    ProtectionStop,
    cancelled_execution,
    not_executed,
    stationary,
    validate_resources,
    verify_result,
)

sys.path.insert(0, str(HERE.parent / "x1_pear/vendor"))
from native import check_idle
from ora_anchor import check_anchor, apply_ora_timing


@dataclass
class Flight:
    boot: str
    done: threading.Event = field(default_factory=threading.Event)
    accepted: str | None = None
    stop_reason: str | None = None
    cancel_sent: bool = False
    terminal: bool = False
    observation_error: str | None = None


class TaskBackend(CalibratedBackend):
    # Slow preparation may run concurrently with Stop. Epoch is checked on dispatch.
    cancellable_preparation = True

    def __init__(self, config, log_dir, profile, *, review_file=None):
        super().__init__(copy.deepcopy(config), log_dir, profile)
        self.config.update(geometry_verified=True, gripper_mapping_verified=True)
        self.control_error = None
        self.last_stop_error = None
        self.recorder = None
        self.ora_anchor = None
        self.review_file = review_file or self.log_dir / "motion-review.json"
        # Legacy protection markers record terminal results, not lost actions.
        # Never clear an independent unknown-motion marker in the log directory.
        if self.review_file.exists():
            kind = json.loads(self.review_file.read_text()).get("kind")
            if kind != "protection":
                self.unknown = True

    def latch_unknown(self, reason):
        with self.lock:
            self.unknown = True
            self.review_file.parent.mkdir(parents=True, exist_ok=True)
            marker = dict(
                machine=self.config["machine_id"],
                kind="unknown",
                boot=getattr(self.active, "boot", None),
                action=getattr(self.active, "accepted", None),
                reason=reason,
                time_unix=time.time(),
            )
            self.review_file.write_text(json.dumps(marker))
            super().latch_unknown(reason)

    def start_feeds(self):
        try:
            self.controls = ControlChannels(self.config)
        except Exception as e:
            self.control_error = str(e)
        super().start_feeds()

    @property
    def motion_enabled(self):
        return bool(
            self.controls
            and self.controls.action.healthy
            and self.controls.stop.healthy
            and not (self.unknown or self.last_stop_error or self.stopping)
        )

    def info(self):
        d = super().info()
        d.update(
            mode="task-execution",
            motion_enabled=self.motion_enabled,
            calibration_profile_verified=True,
            stop_behavior="cancel_motion_and_hold_powered",
            ik_domain=IK_DOMAIN,
            workspace_geometry_verified=False,
            motion_active=self.active is not None,
            stop_pending=self.stopping,
            review_required="unknown" if self.unknown else None,
        )
        d["control_channels"] = self.controls.diagnostics() if self.controls else None
        d["control_connection_error"] = self.control_error
        d["stop_error"] = self.last_stop_error
        d["recording"] = self.recorder.status if self.recorder else {"state": "disabled"}
        d["gripper_command"] = self.config.get("task_gripper_command", {"mode": "linear"})
        try:
            self.camera_frames()
            d["camera_error"] = None
        except NotReady as exc:
            d["camera_error"] = str(exc)
        d["observation_ready"] = d["control_state"] == "started" and not d["camera_error"]
        return d

    def call_native(self, method, params=None, *, stop=False, **kwargs):
        if self.controls is None:
            raise NotReady(self.control_error or "Persistent control channels not initialized")
        return self.controls.request(method, params, stop=stop, **kwargs)

    def ready_to_move(self, *, cameras=True):
        with self.lock:
            if self.unknown:
                raise NotReady("Previous motion outcome unknown; no automatic replay")
            if self.last_stop_error:
                raise NotReady("Stop must be confirmed: " + self.last_stop_error)
            if self.active or self.stopping:
                raise NotReady("Motion or Stop in progress")
            if not self.motion_enabled:
                raise NotReady(self.control_error or "Persistent action/Stop connection unavailable")
            d = self.current()
        status = d["status"]
        # Queue data is polled more slowly than motor telemetry. Resolve an
        # apparent conflict using the action channel, never borrowing Stop.
        try:
            if (
                status.get("actions") or status.get("actions_truncated") or status.get("total_actions")
            ) and not d["robot_info"]["controller_running"]:
                fresh = self.call_native("get_status", timeout=3)
                if fresh["server_boot_id"] != d["server_boot_id"]:
                    raise NotReady("Controller boot changed")
                status = fresh["data"]
            check_idle(status, d["robot_info"])
        except RuntimeError as exc:
            raise NotReady(str(exc)) from exc
        if cameras:
            self.camera_frames()
        return d

    def ora_observation(self):
        # One subscription sample under the same lock as its camera bundle.
        with self.lock:
            if self.active or self.stopping:
                raise NotReady("Wait for the current action to finish")
            obs = self.observe()
            d = self.current()
            key = uuid.uuid4().hex
            self.ora_anchor = (key, d["server_boot_id"])
            return dict(observation=obs, robot_info=d["robot_info"], machine_id=self.config["machine_id"],
                        calibration_id=self.calibration_id, anchor=key, motion_enabled=self.motion_enabled)

    def prepare_actions(self, body):
        epoch = self.epoch
        ora = "_ora_anchor" in body
        with self.lock:
            anchor, self.ora_anchor = self.ora_anchor, None
        try:
            d = self.ready_to_move()
        except ObservationUnavailable as exc:
            # Only a valid, single-use Ora capture can request a new inference.
            # The old target must never be queued for later execution.
            with self.lock:
                if not ora or self.state is None:
                    raise
                check_anchor(anchor, body["_ora_anchor"], self.state[0])
                return dict(epoch=epoch, boot=anchor[1], observation_error=str(exc))
        if ora:
            body = body.copy()
            check_anchor(anchor, body.pop("_ora_anchor"), d)
            speed = float(body.pop("_ora_speed", 1.0))
        chunk = self.build_chunk(body, d)
        if ora:
            apply_ora_timing(chunk, self.config, speed)
            self.validator.validate(chunk["native_request"])
            chunk["source"] = "ora"
        chunk.update(
            execution_enabled=True,
            server_boot_id=d["server_boot_id"],
            calibration_id=self.calibration_id,
            created_at=time.time(),
            official_action_arrays=body,
            scope="dual-arm task; native IK/planning and force protection; torso held",
        )
        dest = self.log_dir / ("chunk-" + uuid.uuid4().hex[:12] + ".json")
        dest.write_text(json.dumps(chunk, indent=2))
        self.log(
            {"event": "task_chunk_prepared", "path": str(dest), "rows": chunk["rows"], "arms": chunk["arms"]}
        )
        return {
            "method": "execute_manipulation",
            "ora": ora,
            "params": chunk["native_request"],
            "boot": d["server_boot_id"],
            "rows": chunk["rows"],
            "epoch": epoch,
            "chunk": dest.stem,
        }

    def prepare_lifecycle(self, op):
        if op == "stop":
            return {}
        if op != "start":
            raise NotReady("Use KSystem Host explicitly for whole-body Home")
        epoch = self.epoch
        self.ready_to_move(cameras=False)
        return {"lifecycle": "start", "epoch": epoch}

    def _interrupted(self, reason):
        self.log(dict(event="not_executed", reason=reason, executed_steps=0))
        # SDK treats an "error" field as unconfirmed admission and issues Stop.
        return dict(status="interrupted", executed_steps=0, reason=reason)

    def _recapture(self, detail):
        self.log(dict(event="not_executed", reason="observation_unavailable",
                      detail=detail, executed_steps=0))
        return dict(status="interrupted", reason="observation_unavailable",
                    detail=detail, executed_steps=0)

    def _permit(self, flight):
        with self.lock:
            if flight is not self.active or flight.stop_reason or not self.motion_enabled:
                return False
            try:
                if self.current()["server_boot_id"] != flight.boot:
                    return False
                self.camera_frames()
            except NotReady as exc:
                if isinstance(exc, ObservationUnavailable):
                    flight.observation_error = str(exc)
                self.log(dict(event="dispatch_withdrawn", reason=str(exc)))
                return False
            return True

    def _cancel_if_accepted(self, flight):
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
            timeout=2,
        )

    def cancel_owned(self, reason):
        with self.lock:
            flight = self.active
            if not flight:
                return
            flight.stop_reason = reason
        self._cancel_if_accepted(flight)

    def execute(self, prepared):
        with self.lock:
            if self.epoch != prepared["epoch"] or self.stopping:
                return self._interrupted("Superseded by Stop")
            if self.active or not self.motion_enabled:
                return self._interrupted("Control unavailable before dispatch")
            if prepared.get("lifecycle") == "start":
                return {"status": "completed"}
            if "observation_error" in prepared:
                if self.state is None or self.state[0]["server_boot_id"] != prepared["boot"]:
                    return self._interrupted("Controller changed during preparation")
                return self._recapture(prepared["observation_error"])
            self.ora_anchor = None
            flight = self.active = Flight(prepared["boot"])

        def accepted(event):
            with self.lock:
                flight.accepted = event["action_id"]
            # If Stop crossed the final dispatch permit, cancel the late acceptance.
            self._cancel_if_accepted(flight)
            self.log(dict(event, chunk=prepared.get("chunk")))

        try:
            message = self.call_native(
                "execute_manipulation",
                prepared["params"],
                write=True,
                expected_boot=flight.boot,
                before_dispatch=lambda: self._permit(flight),
                on_accepted=accepted,
                timeout=90,
            )
            final = message["data"]
            result = verify_result(flight, final)
            with self.lock:
                flight.terminal = True
            self.log(dict(result=final, chunk=prepared.get("chunk")))
            if not_executed(result):
                return self._interrupted(result["code"])
            if cancelled_execution(result, requested=bool(flight.stop_reason)):
                # Native cancellation is final, but KSystem does not count consumed rows.
                # An SDK error receipt invokes Stop; only fresh feedback can confirm it.
                self.log(dict(event="native_cancelled", action_id=flight.accepted,
                              chunk=prepared.get("chunk"), executed_steps=None))
                return dict(status="interrupted", reason="native_cancelled",
                            server_boot_id=flight.boot, action_id=flight.accepted,
                            error="Cancelled during execution; partial row count unknown")
            if type(result.get("status")) is not int or result.get("status") != 0:
                raise RuntimeError(
                    f"Native action {flight.accepted}: {result.get('code')} ({result.get('stage')})"
                )
            contacts = self.validate_native_result(result)
            if contacts:
                # A settled force stop ends this trajectory. The SDK requires
                # an integer for step feedback, which KSystem does not supply.
                detail = f"{', '.join(contacts)} / force_threshold_reached"
                self.log(dict(event="force_stop_settled", chunk=prepared.get("chunk"),
                              action_id=flight.accepted, resources=contacts, executed_steps=None))
                receipt = dict(status="interrupted", error=detail)
                if not flight.stop_reason:
                    receipt["completion_policy"] = result["completion_policy"]
                return receipt
            return dict(status="completed", executed_steps=prepared["rows"])
        except NotExecuted as exc:
            # The worker acknowledged that the final permit was withdrawn.
            with self.lock:
                if (prepared.get("ora") and flight.observation_error and flight.accepted is None
                        and not flight.stop_reason and self.motion_enabled and self.epoch == prepared["epoch"]
                        and self.state and self.state[0]["server_boot_id"] == flight.boot):
                    return self._recapture(flight.observation_error)
            return self._interrupted(str(exc))
        except ProtectionStop as exc:
            # Hardware stopped mid-block. Report the interruption without
            # guessing a step count. The console owns evaluation and recording.
            self.log(
                dict(
                    event="protection_stop", error=str(exc), executed_steps=None, chunk=prepared.get("chunk")
                )
            )
            return dict(status="interrupted", error=str(exc))
        except Exception as exc:
            # There is no native per-waypoint counter. Never guess a partial count.
            try:
                self.cancel_owned("x1_roboapi_unknown_result")
            except Exception as cancel_error:
                self.log(dict(cancel_error=str(cancel_error)))
            self.latch_unknown(str(exc))
            self.log(dict(error=str(exc), executed_steps=None, chunk=prepared.get("chunk")))
            return dict(status="interrupted", error=str(exc) + "; partial row count unknown, no replay")
        finally:
            with self.lock:
                self.active = None
                flight.done.set()

    def validate_native_result(self, result):
        return validate_resources(result, self.log)

    def stop(self):
        self.begin_stop()
        return self.finish_stop()

    def begin_stop(self):
        with self.lock:
            if self.stopping:
                raise NotReady("Stop in progress")
            self.stopping = True
            self.ora_anchor = None
            self.epoch += 1
            if self.active:
                self.active.stop_reason = "roboapi_task_stop"

    def _confirm_idle(self, boot, deadline):
        # The native action receipt can precede the queue and servo updates.
        # Retry reads only, within server.confirm_stop's 2.5 s response window.
        attempts = 0
        while time.monotonic() < deadline:
            attempts += 1
            status = self.call_native("get_status", stop=True, timeout=1)
            state = self.call_native("get_robot_info", stop=True, timeout=1)
            boot = boot or status.get("server_boot_id")
            if not boot or status.get("server_boot_id") != boot or state.get("server_boot_id") != boot:
                raise NotReady("Stop not confirmed: controller identity changed or missing")
            queue, info = status["data"], state["data"]
            if stationary(queue, info):
                self.log(dict(event="stop_confirmed", attempts=attempts))
                return
            if attempts == 1:
                self.log(dict(event="stop_waiting", queue=queue, sensor_stale=info.get("sensor_stale"),
                              controller_running=info.get("controller_running"),
                              controller_finished=info.get("controller_finished"),
                              valid_motors=sum(bool(v) for v in info.get("motor_angles_valid", [])),
                              arms=[{k: arm.get(k) for k in ("running", "finished", "servo_active", "servo_braking")}
                                    for arm in info.get("arms", [])]))
            time.sleep(0.05)
        raise NotReady("Fresh idle queue and stationary arms not confirmed")

    def finish_stop(self):
        deadline = time.monotonic() + 2.2
        with self.lock:
            flight = self.active
        try:
            if flight:
                self.cancel_owned("roboapi_task_stop")
                if not flight.done.wait(2):
                    raise NotReady("Motion terminal receipt pending; confirm Stop again")
            self._confirm_idle(flight.boot if flight else None, deadline)
            self.last_stop_error = None
            return {"status": "stopped", "scope": "motion_cancelled_powered_hold", "motors_disabled": False}
        except Exception as e:
            self.last_stop_error = str(e) or "Stop not confirmed"
            self.log({"event": "stop_failed", "error": self.last_stop_error, "stop_confirmed": False})
            raise
        finally:
            with self.lock:
                self.stopping = False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=18766)
    p.add_argument("--log-dir", type=Path, default=ROOT / "work/roboapi-task-execution-20261211")
    p.add_argument("--profile", type=Path, default=HERE / "runtime/console/dual-calibration.json")
    p.add_argument("--recordings-dir", type=Path, default=HERE / "runtime/recordings")
    p.add_argument("--camera-fps", type=float, help="Override camera transport FPS for this process only")
    p.add_argument("--no-recordings", action="store_true", help="Disable local multi-view capture")
    p.add_argument(
        "--verify-readonly",
        type=int,
        default=0,
        help="Verify persistent queries before serving; never sends a movement or Cancel",
    )
    a = p.parse_args()
    cfg = json.loads((HERE / "config.json").read_text())
    if a.camera_fps is not None:
        if not 0 < a.camera_fps <= 60:p.error("Invalid camera FPS")
        cfg["camera_transport_fps"]=a.camera_fps
    b = TaskBackend(
        cfg, a.log_dir, a.profile, review_file=HERE / "runtime" / ("review-" + cfg["machine_id"] + ".json")
    )
    s = make_server(b, a.port, allow_motion=True)
    b.start_feeds()
    if a.verify_readonly:
        if not 1 <= a.verify_readonly <= 1000:
            raise ValueError("Invalid read-only verification count")
        try:
            if not b.controls:
                raise RuntimeError(b.control_error or "No persistent channels")
            before = b.controls.diagnostics()
            for _ in range(a.verify_readonly):
                b.call_native("get_robot_info", timeout=5)
            state = b.call_native("get_robot_info", stop=True, timeout=5)["data"]
            status = b.call_native("get_status", stop=True, timeout=5)["data"]
            report = {
                "readonly_queries": a.verify_readonly,
                "before": before,
                "after": b.controls.diagnostics(),
                "controller_running": state["controller_running"],
                "stability_status": state["stability_status"],
                "active_actions": status["actions"],
                "arm_faults": [x["faulted"] for x in state["arms"]],
                "motion_commands_sent": 0,
            }
            (b.log_dir / "connection-verification.json").write_text(json.dumps(report, indent=2))
            print(
                "Persistent read-only verification passed: "
                + str(a.verify_readonly)
                + " requests, no motion commands.",
                flush=True,
            )
        except Exception:
            s.server_close()
            b.close()
            raise
    if not a.no_recordings:
        recorder = TaskRecorder(b, HERE / "runtime/console/tasks", a.recordings_dir)
        try:
            recorder.start()
            b.recorder = recorder
        except (OSError, RuntimeError) as exc:
            print(f"Recording unavailable: {exc}", file=sys.stderr, flush=True)
    print("Task adapter listening; check /v1/info for readiness. Stop cancels and holds.", flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        if b.active:
            b.stop()
    finally:
        s.server_close()
        b.close()
        if b.recorder:
            b.recorder.close()


if __name__ == "__main__":
    main()
