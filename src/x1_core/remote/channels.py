"""Direct multi-channel local WebSocket connections to KSystem Manipulation.

Generalizes ``x1_skydive/direct.py`` using ``RobotProfile``:
- Reads the Manipulation token over SSH from ``profile.controller.token_path``
  (never placing tokens on argv or persisting them locally).
- Opens isolated ``action``, ``stop``, and ``state`` WebSockets directly to the
  robot's Manipulation service, verifying ``machine_id``, ``model_name``, and
  ``expected_model_digest``.
- Guarantees emergency ``cancel`` dispatches immediately without any preflight
  ``get_status`` / ``get_robot_info`` queries.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import shlex
import subprocess
import threading
import time
from typing import Any

from x1_core.profile import RobotProfile
from x1_core.protocol.native import DispatchRejected, Native, NotExecuted, check_idle
from x1_core.remote.ssh import build_ssh_base_argv


def read_credentials_over_ssh(
    profile: RobotProfile,
    *,
    timeout: float = 15.0,
) -> tuple[str, str]:
    """Read Manipulation auth token over SSH and return ``(direct_host, token)``."""
    argv = [
        *build_ssh_base_argv(profile),
        f"cat {shlex.quote(profile.controller.token_path)}",
    ]
    proc = subprocess.run(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=timeout,
        check=False,
    )
    raw = proc.stdout.strip()
    if proc.returncode != 0 or not (32 <= len(raw) <= 256):
        raise RuntimeError(
            f"Cannot read Manipulation credentials over SSH from {profile.controller.token_path}"
        )
    return profile.direct_host, raw.decode("utf-8")


class ControlChannel:
    """Isolated direct KSystem WebSocket channel (role ``'action'`` or ``'stop'``)."""

    def __init__(
        self,
        host: str,
        token: str,
        role: str,
        profile: RobotProfile,
        *,
        native_factory: Callable[..., Native] = Native,
        heartbeat_interval_s: float = 0.5,
    ) -> None:
        if role not in ("action", "stop"):
            raise ValueError(f"ControlChannel role must be 'action' or 'stop', got {role!r}")
        self.role = role
        self.profile = profile
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self._heartbeat_interval_s = heartbeat_interval_s
        self.client = native_factory(
            host=host,
            port=profile.controller.manipulation_port,
            ws_path=profile.controller.manipulation_ws_path,
            token=token,
        )
        self.boot = self.client.boot
        try:
            actual_machine = self.client.hello.get("info", {}).get("machine_id")
            if actual_machine != profile.machine_id:
                raise RuntimeError(
                    f"Unexpected X1 machine_id: expected {profile.machine_id!r}, got {actual_machine!r}"
                )
            if role == "action":
                teleop = self.client.request("get_teleop_profile")
                if (
                    teleop.get("model_name") != profile.model_name
                    or teleop.get("model_digest") != profile.expected_model_digest
                ):
                    raise RuntimeError(
                        f"Unexpected X1 model/digest on {profile.machine_id}: "
                        f"{teleop.get('model_name')} / {teleop.get('model_digest')}"
                    )
            self.client.request("get_status")
        except BaseException:
            self.close()
            raise
        threading.Thread(target=self._heartbeat_loop, daemon=True).start()

    @property
    def healthy(self) -> bool:
        return not self.closed.is_set()

    def _heartbeat_loop(self) -> None:
        while not self.closed.wait(self._heartbeat_interval_s):
            if not self.lock.acquire(False):
                continue
            try:
                if self.healthy:
                    self.client.request("get_status", timeout=5.0)
            except Exception:
                self.close()
            finally:
                self.lock.release()

    def close(self) -> None:
        self.closed.set()
        self.client.close()

    def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        write: bool = True,
        expected_boot: str | None = None,
        timeout: float = 90.0,
        preflight_idle: bool = True,
        require_enabled: bool = True,
        request_builder: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]] | None = None,
        before_dispatch: Callable[[], bool] | None = None,
        on_accepted: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        if write:
            if expected_boot != self.boot:
                raise ValueError("Controller boot mismatch before dispatch")
            if self.role == "stop" and method != "cancel":
                raise ValueError("Stop channel permits only 'cancel' writes")
            if self.role == "action" and method not in ("execute_manipulation", "step"):
                raise ValueError(f"Unsupported write method {method!r} on action channel")
        elif self.role != "action":
            raise ValueError("Queries must use the action channel or a dedicated StateFeed")

        with self.lock:
            if not self.healthy:
                raise RuntimeError("Controller connection changed")
            try:
                if not write:
                    res = self.client.request(method, params, write=False, timeout=timeout)
                    return {"data": res}

                dispatch_method = method
                dispatch_params: Mapping[str, Any] = params or {}

                # Emergency cancel MUST dispatch immediately without preflight queries.
                if method != "cancel" and (
                    method == "step" or preflight_idle or request_builder is not None
                ):
                    status = self.client.request("get_status")
                    info = self.client.request("get_robot_info")
                    try:
                        if preflight_idle:
                            check_idle(
                                status,
                                info,
                                require_enabled=require_enabled,
                                expected_motor_count=self.profile.motor_count,
                            )
                        if request_builder is not None:
                            dispatch_params = request_builder(dispatch_params, info)
                    except (RuntimeError, ValueError) as exc:
                        raise NotExecuted(str(exc)) from exc

                    if before_dispatch is not None and not before_dispatch():
                        raise NotExecuted("Withdrawn before dispatch")
                    if method == "step":
                        dispatch_method = "execute_manipulation"

                elif method != "cancel" and before_dispatch is not None and not before_dispatch():
                    raise NotExecuted("Withdrawn before dispatch")

                result = self.client.request(
                    dispatch_method,
                    dispatch_params,
                    write=True,
                    timeout=timeout,
                    emit=on_accepted,
                )
                return {"data": result}
            except (NotExecuted, DispatchRejected):
                raise
            except BaseException:
                self.close()
                raise


class DirectControlPair:
    """Paired direct ``stop`` and ``action`` channels with ``stop`` reserved first."""

    def __init__(
        self,
        profile: RobotProfile,
        *,
        host: str | None = None,
        token: str | None = None,
        native_factory: Callable[..., Native] = Native,
    ) -> None:
        if host is None or token is None:
            resolved_host, resolved_token = read_credentials_over_ssh(profile)
            host = host or resolved_host
            token = token or resolved_token
        self.profile = profile
        self.stop = ControlChannel(
            host, token, "stop", profile, native_factory=native_factory
        )
        try:
            self.action = ControlChannel(
                host, token, "action", profile, native_factory=native_factory
            )
            if self.action.boot != self.stop.boot:
                raise RuntimeError("Controller restarted while connecting direct channels")
        except BaseException:
            self.stop.close()
            if hasattr(self, "action"):
                self.action.close()
            raise

    @property
    def boot(self) -> str:
        return self.action.boot

    def execute(
        self,
        params: Mapping[str, Any],
        *,
        timeout: float = 90.0,
        preflight_idle: bool = True,
        require_enabled: bool = True,
        request_builder: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]] | None = None,
        before_dispatch: Callable[[], bool] | None = None,
        on_accepted: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        if not self.stop.healthy:
            raise RuntimeError("Reserved Stop channel unavailable; no action dispatched")
        return self.action.request(
            "execute_manipulation",
            params,
            write=True,
            expected_boot=self.boot,
            timeout=timeout,
            preflight_idle=preflight_idle,
            require_enabled=require_enabled,
            request_builder=request_builder,
            before_dispatch=before_dispatch,
            on_accepted=on_accepted,
        )

    def cancel(self, *, reason: str, arm_id: int | None = None, timeout: float = 5.0) -> dict[str, Any]:
        return self.stop.request(
            "cancel",
            {"reason": reason, "arm_id": arm_id},
            write=True,
            expected_boot=self.stop.boot,
            timeout=timeout,
            preflight_idle=False,
        )

    def close(self) -> None:
        self.action.close()
        self.stop.close()


@dataclass(frozen=True)
class StateSnapshot:
    robot_info: dict[str, Any]
    status: dict[str, Any]
    last_sequence_advance_monotonic: float

    @property
    def age_s(self) -> float:
        return max(0.0, time.monotonic() - self.last_sequence_advance_monotonic)


class StateFeed:
    """Dedicated read-only direct KSystem WebSocket connection. Never sends commands."""

    def __init__(
        self,
        host: str,
        token: str,
        profile: RobotProfile,
        expected_boot: str | None = None,
        *,
        native_factory: Callable[..., Native] = Native,
        poll_interval_s: float = 0.12,
        status_interval_s: float = 0.45,
    ) -> None:
        self.profile = profile
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self._poll_interval_s = poll_interval_s
        self._status_interval_s = status_interval_s
        self._snapshot: StateSnapshot | None = None
        self._status: dict[str, Any] = {}
        self._last_status_check = 0.0
        self._last_advance = 0.0

        self.client = native_factory(
            host=host,
            port=profile.controller.manipulation_port,
            ws_path=profile.controller.manipulation_ws_path,
            token=token,
        )
        self.boot = self.client.boot
        try:
            actual_machine = self.client.hello.get("info", {}).get("machine_id")
            if actual_machine != profile.machine_id:
                raise RuntimeError("Controller session machine_id mismatch")
            if expected_boot is not None and self.client.boot != expected_boot:
                raise RuntimeError("Controller session boot mismatch")
            self.refresh()
        except BaseException:
            self.close()
            raise
        threading.Thread(target=self._loop, daemon=True).start()

    def refresh(self) -> StateSnapshot:
        now = time.monotonic()
        if self._snapshot is None or (now - self._last_status_check) >= self._status_interval_s:
            self._status = self.client.request("get_status", timeout=5.0)
            self._last_status_check = now
        sent = time.monotonic()
        info = self.client.request("get_robot_info", timeout=5.0)
        with self.lock:
            if (
                self._snapshot is None
                or info.get("sensor_sequence") != self._snapshot.robot_info.get("sensor_sequence")
            ):
                self._last_advance = sent
            snap = StateSnapshot(
                robot_info=info,
                status=self._status,
                last_sequence_advance_monotonic=self._last_advance,
            )
            self._snapshot = snap
            return snap

    def _loop(self) -> None:
        try:
            while not self.closed.wait(self._poll_interval_s):
                self.refresh()
        except Exception:
            self.close()

    def read(self) -> StateSnapshot:
        with self.lock:
            if self.closed.is_set() or self._snapshot is None:
                raise RuntimeError("Controller connection changed")
            return self._snapshot

    def close(self) -> None:
        self.closed.set()
        self.client.close()
