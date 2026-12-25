"""X1 dual evaluation loop for roboapi 0.5.0. No changes to site-packages."""
import json
import logging
import threading
import time
from importlib.metadata import version

import numpy as np
from PIL import Image
from roboapi import dual_run, policy
from roboapi.dual_policy import predict_dual
from task_receipts import stationary


class NativeCancelled(RuntimeError):
    """The current run ended under native control, without a row count."""


def yam_image(rgb):
    """Match the X1 offline center-crop trial, keeping the incoming RGB frame intact."""
    image = Image.fromarray(rgb)
    width, height = image.size
    unit = min(width // 4, height // 3)
    left, top = (width - 4 * unit) // 2, (height - 3 * unit) // 2
    box = (left, top, left + 4 * unit, top + 3 * unit)
    return np.asarray(image.crop(box).resize((640, 480), Image.Resampling.LANCZOS))


class X1PolicyClient(policy.OpenAIChatPolicyClient):
    """Apply the same transform to console and local Policy API inferences only."""

    def infer_dual(self, **kwargs):
        if self._robot != "yam":
            return super().infer_dual(**kwargs)
        for name in ("head", "left_wrist", "right_wrist"):
            kwargs[name] = yam_image(kwargs[name])
        chunk = super().infer_dual(**kwargs)
        logging.getLogger(__name__).info(
            "YAM center crop 640x480 x3 request_id=%s warnings=%s", chunk.request_id,
            [w.get("code") for w in chunk.warnings],
        )
        return chunk


class X1DualRun(dual_run.DualRun):
    """Keep evaluation running without replaying a rejected or interrupted plan."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._skipped = 0
        self._contacts = 0
        self._cancel_boot = None
        self._receipts = threading.local()
        # SDK dispatch returns just (count, completed). Keep the same response
        # until it has been read and validated by the SDK. Never issue a second POST.
        self.device._http.event_hooks["response"].append(self._capture)

    def _capture(self, response):
        if response.request.method == "POST":
            if response.request.url.path == "/v1/actions":
                self._receipts.response = response
            elif response.request.url.path == "/v1/stop":
                self._receipts.stop = response

    def start(self, instruction, *, new_task=False):
        # Recover only a known cancellation, before buying another inference.
        # The SDK owns its pending motion and releases it on a real Stop receipt.
        with self._command_lock:
            if self._cancel_boot and self._mode == "idle":
                data = self.device._request("GET", "/v1/diagnostics")
                adapter = data["adapter"]
                if (data["server_boot_id"] != self._cancel_boot
                        or adapter["unknown_motion_outcome"] or adapter["motion_active"]
                        or adapter["stop_pending"] or data["status"].get("hold_requested")
                        or not stationary(data["status"], data["robot_info"])):
                    raise RuntimeError("上一动作已取消，尚未确认原控制器空闲。未启动新任务。")
                if self.device._motion is not None:
                    self.device.stop()
                self._cancel_boot = None
                self._robot_control_state(refresh=True)
        return super().start(instruction, new_task=new_task)

    def _dispatch(self, actions):
        self._receipts.response = self._receipts.stop = None
        try:
            try:
                count, complete = self.device.dispatch(actions, stop_event=self._abort)
            except RuntimeError:
                action, stop = self._receipts.response, self._receipts.stop
                if action is None or stop is None or action.status_code != 200:
                    raise
                receipt = action.json()
                if (receipt.get("status") == "interrupted" and receipt.get("reason") == "native_cancelled"
                        and receipt.get("server_boot_id") and receipt.get("action_id")):
                    if stop.status_code == 503 and stop.json().get("stop_confirmed") is False:
                        self._cancel_boot = receipt["server_boot_id"]
                    elif stop.status_code != 200 or stop.json().get("status") != "stopped":
                        raise
                    else:
                        self._robot_control_state(refresh=True)
                    raise NativeCancelled("KSystem 已取消当前动作，本轮结束。不会重放旧轨迹。") from None
                if self._abort.is_set() or stop.status_code != 200:
                    raise
                detail = receipt.get("error")
                if (receipt.get("status") != "interrupted" or stop.json().get("status") != "stopped"
                        or receipt.get("completion_policy") != "force_stop_settled"):
                    raise
                # SDK Stop sets the local started bit false. Refresh from live
                # GET /info; never call Start, Home or re-submit an old action.
                if not self._robot_control_state(refresh=True):
                    raise
                # No per-waypoint feedback exists. Never report zero for this block.
                return None, False, detail
            response = self._receipts.response
            if not complete and count == 0 and response is not None and response.status_code == 200:
                receipt = response.json()
                if (receipt.get("status") == "interrupted" and not receipt.get("error")
                        and receipt.get("reason") in ("target_unreachable", "stability_violation")):
                    return count, complete, receipt["reason"]
            return count, complete, None
        finally:
            self._receipts.response = self._receipts.stop = None

    def status(self):
        status = super().status()
        status.update(x1_skip_unexecuted=True, skipped_blocks=self._skipped,
                      contact_count=self._contacts,
                      policy_image_mode="center_crop_640x480" if self.robot == "yam" else "original")
        return status

    def _record_contact(self, chunk, detail):
        self._contacts += 1
        self._write_event("contacts", dict(time_unix=time.time(), request_id=chunk.request_id,
                          reason=detail, requested_steps=len(chunk), executed_steps=None, round=self._rounds))
        self.records.event(f"{detail}. 当前轨迹已结束，重新取图和读取实测位姿。", "warning")
        # The SDK needs an exact executed count for every turn. Replace only
        # the policy session, keeping the task, observations and video alive.
        self.policy.end_session("force contact, partial execution unknown")
        if not self._abort.is_set():
            self.policy.prepare_session()
            self.policy.begin_session()

    def _record_skip(self, chunk, reason):
        self._skipped += 1
        entry = dict(time_unix=time.time(), request_id=chunk.request_id, round=self._rounds,
                     reason=reason, requested_steps=len(chunk), executed_steps=0,
                     skipped_blocks=self._skipped)
        self.records.event(f"Skipped block {self._rounds} ({reason}), 0/{len(chunk)} steps. Reobserving.")
        self._write_event("skipped", entry)

    def _write_event(self, name, entry):
        task = self.tasks.current()
        if task:
            entry["run"] = task["runs"]
            try:
                with (self.tasks.root / task["id"] / f"{name}.jsonl").open("a") as stream:
                    stream.write(json.dumps(entry) + "\n")
            except OSError as exc:
                self.records.event(f"Could not save {name} record: {exc}", "warning")

    def _run(self, rotations):
        self._skipped = self._contacts = 0
        reason, inference, infer_ms = "stopped", None, None
        self.records.event("Task started")
        try:
            self.policy.prepare_session()
            if self._abort.is_set():
                return
            self.policy.begin_session()
            while not self._abort.is_set():
                inference = (time.time(), time.perf_counter())
                self.records.begin_inference(*inference)
                state, poses, images = self._observation()
                if self._abort.is_set():
                    break
                self.records.set_phase("inference")
                start = time.perf_counter()
                chunk, actions = predict_dual(self.policy, rotations, state, poses, images,
                                              self._instruction, self.chunk_range)
                infer_ms = (time.perf_counter() - start) * 1000
                if self._abort.is_set():
                    break
                self.records.set_phase("execution", infer_ms)
                count, complete, detail = self._dispatch(actions)
                if count is not None:
                    self.policy.record_execution(chunk, count, completed=complete and count == len(chunk))
                self.records.record_inference(*inference, result={
                    "infer_ms": infer_ms, "_monitor": {"request_id": chunk.request_id},
                })
                inference = None
                with self._lock:
                    self._rounds += 1
                    if count is not None:
                        self._executed_steps += count
                    self._request_id = chunk.request_id
                if count is None:
                    self._record_contact(chunk, detail)
                    continue
                if self._abort.is_set():
                    break
                if detail:
                    self._record_skip(chunk, detail)
                    continue
                if not complete:
                    reason = "action interrupted"
                    with self._lock:
                        self._error = "Robot Client interrupted the action block."
                    break
        except NativeCancelled as exc:
            reason = "cancelled"
            self.records.event(str(exc), "warning")
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            reason = "error"
            self.records.event(f"Dual-arm run ended: {exc}", "error")
            if inference is not None:
                self.records.record_inference(*inference, exc=exc)
                inference = None
            with self._lock:
                self._error = str(exc)
        finally:
            if inference is not None:
                self.records.record_inference(*inference)
            try:
                self.policy.end_session(reason)
            finally:
                self.policy.close()
                try:
                    self.tasks.finish(reason, infer_ms=infer_ms)
                finally:
                    self.records.event(f"Task {reason}")
                    with self._lock:
                        self._mode = "idle"
                        if self._thread is threading.current_thread():
                            self._thread = None


if __name__ == "__main__":
    from roboapi.cli import app

    if version("roboapi") != "0.5.0":
        raise SystemExit("Check X1 dispatch and feedback compatibility before upgrading roboapi.")
    # dual_console imports both classes at startup. Override only in this process.
    dual_run.DualRun = X1DualRun
    policy.OpenAIChatPolicyClient = X1PolicyClient
    raise SystemExit(app.cli())
