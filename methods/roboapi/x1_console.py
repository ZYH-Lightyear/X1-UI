"""X1 dual evaluation loop for roboapi 0.5.0. No changes to site-packages."""

from __future__ import annotations

from importlib.metadata import version
import json
import logging
import threading
import time
from typing import Any

import numpy as np
from PIL import Image

from methods.roboapi._sdk_compat import (
    DualRunBase,
    OpenAIChatPolicyClientBase,
    predict_dual,
)
from x1_core.protocol.receipts import is_stationary


class NativeCancelled(RuntimeError):
    """The current run ended under native control, without a row count."""


def yam_image(rgb: np.ndarray) -> np.ndarray:
    """4:3 center-crop to 640x480 RGB, leaving the incoming frame intact."""
    image = Image.fromarray(rgb)
    width, height = image.size
    unit = min(width // 4, height // 3)
    left, top = (width - 4 * unit) // 2, (height - 3 * unit) // 2
    box = (left, top, left + 4 * unit, top + 3 * unit)
    return np.asarray(image.crop(box).resize((640, 480), Image.Resampling.LANCZOS))


class X1PolicyClient(OpenAIChatPolicyClientBase):
    """Apply YAM 4:3 center crop to console and local Policy API inferences."""

    def infer_dual(self, **kwargs: Any) -> Any:
        if self._robot != "yam":
            return super().infer_dual(**kwargs)
        for name in ("head", "left_wrist", "right_wrist"):
            kwargs[name] = yam_image(kwargs[name])
        chunk = super().infer_dual(**kwargs)
        logging.getLogger(__name__).info(
            "YAM center crop 640x480 x3 request_id=%s warnings=%s",
            chunk.request_id,
            [w.get("code") for w in chunk.warnings],
        )
        return chunk


class X1DualRun(DualRunBase):
    """Keep evaluation running without replaying a rejected or interrupted plan."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._skipped = 0
        self._contacts = 0
        self._cancel_boot: str | None = None
        self._receipts = threading.local()
        self.device._http.event_hooks["response"].append(self._capture)

    def _capture(self, response: Any) -> None:
        if response.request.method == "POST":
            if response.request.url.path == "/v1/actions":
                self._receipts.response = response
            elif response.request.url.path == "/v1/stop":
                self._receipts.stop = response

    def start(self, instruction: str, *, new_task: bool = False) -> Any:
        with self._command_lock:
            if self._cancel_boot and self._mode == "idle":
                data = self.device._request("GET", "/v1/diagnostics")
                adapter = data["adapter"]
                if (
                    data["server_boot_id"] != self._cancel_boot
                    or adapter.get("motion_active")
                    or adapter.get("stop_pending")
                    or data["status"].get("hold_requested")
                    or not is_stationary(data["status"], data["robot_info"])
                ):
                    raise RuntimeError("上一动作已取消，尚未确认原控制器空闲。未启动新任务。")
                if self.device._motion is not None:
                    self.device.stop()
                self._cancel_boot = None
                self._robot_control_state(refresh=True)
        return super().start(instruction, new_task=new_task)

    def _dispatch(self, actions: Any) -> tuple[int | None, bool, str | None]:
        self._receipts.response = self._receipts.stop = None
        try:
            try:
                count, complete = self.device.dispatch(actions, stop_event=self._abort)
            except RuntimeError:
                action = getattr(self._receipts, "response", None)
                stop = getattr(self._receipts, "stop", None)
                if action is None or stop is None or action.status_code != 200:
                    raise
                receipt = action.json()
                if (
                    receipt.get("status") == "interrupted"
                    and receipt.get("reason") == "native_cancelled"
                    and receipt.get("server_boot_id")
                    and receipt.get("action_id")
                ):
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
                if (
                    receipt.get("status") != "interrupted"
                    or stop.json().get("status") != "stopped"
                    or receipt.get("completion_policy") != "force_stop_settled"
                ):
                    raise
                if not self._robot_control_state(refresh=True):
                    raise
                return None, False, detail
            response = getattr(self._receipts, "response", None)
            if not complete and count == 0 and response is not None and response.status_code == 200:
                receipt = response.json()
                if (
                    receipt.get("status") == "interrupted"
                    and not receipt.get("error")
                    and receipt.get("reason") in ("target_unreachable", "stability_violation")
                ):
                    return count, complete, receipt["reason"]
            return count, complete, None
        finally:
            self._receipts.response = self._receipts.stop = None

    def status(self) -> dict[str, Any]:
        status = super().status()
        status.update(
            x1_skip_unexecuted=True,
            skipped_blocks=self._skipped,
            contact_count=self._contacts,
            policy_image_mode="center_crop_640x480" if self.robot == "yam" else "original",
        )
        return status

    def _record_contact(self, chunk: Any, detail: str | None) -> None:
        self._contacts += 1
        self._write_event(
            "contacts",
            {
                "time_unix": time.time(),
                "request_id": chunk.request_id,
                "reason": detail,
                "requested_steps": len(chunk),
                "executed_steps": None,
                "round": self._rounds,
            },
        )
        self.records.event(f"{detail}. 当前轨迹已结束，重新取图和读取实测位姿。", "warning")
        self.policy.end_session("force contact, partial execution unknown")
        if not self._abort.is_set():
            self.policy.prepare_session()
            self.policy.begin_session()

    def _record_skip(self, chunk: Any, reason: str) -> None:
        self._skipped += 1
        entry = {
            "time_unix": time.time(),
            "request_id": chunk.request_id,
            "round": self._rounds,
            "reason": reason,
            "requested_steps": len(chunk),
            "executed_steps": 0,
            "skipped_blocks": self._skipped,
        }
        self.records.event(
            f"Skipped block {self._rounds} ({reason}), 0/{len(chunk)} steps. Reobserving."
        )
        self._write_event("skipped", entry)

    def _write_event(self, name: str, entry: dict[str, Any]) -> None:
        task = self.tasks.current()
        if task:
            entry["run"] = task["runs"]
            try:
                with (self.tasks.root / task["id"] / f"{name}.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(entry) + "\n")
            except OSError as exc:
                self.records.event(f"Could not save {name} record: {exc}", "warning")

    def _run(self, rotations: Any) -> None:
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
                chunk, actions = predict_dual(
                    self.policy,
                    rotations,
                    state,
                    poses,
                    images,
                    self._instruction,
                    self.chunk_range,
                )
                infer_ms = (time.perf_counter() - start) * 1000
                if self._abort.is_set():
                    break
                self.records.set_phase("execution", infer_ms)
                count, complete, detail = self._dispatch(actions)
                if count is not None:
                    self.policy.record_execution(
                        chunk, count, completed=complete and count == len(chunk)
                    )
                self.records.record_inference(
                    *inference,
                    result={
                        "infer_ms": infer_ms,
                        "_monitor": {"request_id": chunk.request_id},
                    },
                )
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


def main() -> int:
    from roboapi import dual_run, policy
    from roboapi.cli import app

    if version("roboapi") != "0.5.0":
        raise SystemExit("Check X1 dispatch and feedback compatibility before upgrading roboapi.")
    dual_run.DualRun = X1DualRun
    policy.OpenAIChatPolicyClient = X1PolicyClient
    return int(app.cli() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
