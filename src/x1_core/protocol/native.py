"""Pure-stdlib KSystem Manipulation v1 client and preflight idle validator.

Designed to run both locally on the workstation (direct WebSocket mode) and
inside the zero-install in-memory onboard SSH worker. Zero hardcoded robot IPs,
ports, or token paths.
"""

from __future__ import annotations

from pathlib import Path
import select
import time
from typing import Any, Callable, Mapping

try:
    from x1_core.protocol.wire import WS, mp_pack, mp_unpack
except ImportError:  # In-memory onboard SSH bundle fallback
    from wire import WS, mp_pack, mp_unpack  # type: ignore[no-redef]


DEFAULT_NATIVE_MAX_BYTES = 2 * 1024 * 1024


class DispatchRejected(RuntimeError):
    """An explicit, correlated rejection before any native action was accepted."""


class NotExecuted(RuntimeError):
    """Proves no native KSystem action was accepted; the control channel stays valid."""


class Native:
    """Correlated, non-replaying KSystem Manipulation v1 binary MessagePack client."""

    def __init__(
        self,
        session_id: str | None = None,
        session_boot: str | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8990,
        ws_path: str = "/manipulation/v1",
        token: str | None = None,
        token_path: str | Path | None = None,
        timeout: float = 3.0,
        max_message_bytes: int = DEFAULT_NATIVE_MAX_BYTES,
    ) -> None:
        if token is None:
            if token_path is None:
                raise ValueError("Either token or token_path must be provided to Native")
            auth_token = Path(token_path).read_text(encoding="utf-8").strip()
        else:
            auth_token = token.strip()
        if not auth_token:
            raise ValueError("Manipulation authentication token must not be empty")

        self.max_message_bytes = max_message_bytes
        self.w = WS(
            host,
            port,
            path=ws_path,
            timeout=timeout,
            max_message_bytes=max_message_bytes,
        )
        try:
            hello: dict[str, Any] = {"v": 1, "type": "hello", "token": auth_token}
            if session_id:
                if not session_boot:
                    raise ValueError("Session reuse requires the original controller boot")
                hello.update(client_session_id=session_id, server_boot_id=session_boot)
            self.w.send_binary(mp_pack(hello, max_bytes=max_message_bytes))
            self.hello = mp_unpack(self.w.recv(), max_bytes=max_message_bytes)
            if not isinstance(self.hello, dict) or self.hello.get("type") != "hello":
                reason = (
                    self.hello.get("error", self.hello.get("code", "invalid_hello"))
                    if isinstance(self.hello, dict)
                    else "invalid_hello"
                )
                raise RuntimeError("Controller connection rejected: " + str(reason))
            if session_id and (
                self.hello.get("client_session_id") != session_id
                or self.hello.get("server_boot_id") != session_boot
            ):
                raise RuntimeError("Resumed session identity mismatch")
        except BaseException:
            self.w.close()
            raise

        self.boot: str = self.hello["server_boot_id"]
        # A resumed session retains its request/result cache. Never restart at
        # request 1 or risk interpreting a historical action as a new request.
        self.seq: int = time.time_ns()

    def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        write: bool = False,
        timeout: float = 10.0,
        emit: Callable[[dict[str, Any]], None] | None = None,
    ) -> Any:
        self.seq += 1
        seq = str(self.seq)
        accepted: str | None = None
        envelope = {
            "v": 1,
            "type": "call" if write else "query",
            "server_boot_id": self.boot,
            "request_seq": seq,
            "method": method,
            "params": dict(params) if params is not None else {},
        }
        self.w.send_binary(mp_pack(envelope, max_bytes=self.max_message_bytes))

        deadline = time.monotonic() + timeout
        last_ping = 0.0
        while time.monotonic() < deadline:
            if time.monotonic() - last_ping > 0.5:
                self.w.send_binary(
                    mp_pack(
                        {"v": 1, "type": "ping", "server_boot_id": self.boot},
                        max_bytes=self.max_message_bytes,
                    )
                )
                last_ping = time.monotonic()
            # Finite motions may produce no frames between accepted and result.
            # Wait without entering the per-frame socket timeout, and keep the
            # session heartbeat alive. Never resend the original request.
            if not self.w._buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                readable, _, _ = select.select([self.w.sock], [], [], min(0.1, remaining))
                if not readable:
                    continue
            # A socket timeout is an unknown outcome, never a reason to resend.
            reply = mp_unpack(self.w.recv(), max_bytes=self.max_message_bytes)
            if reply.get("server_boot_id") != self.boot:
                raise RuntimeError("Controller boot changed; no replay")
            if reply.get("request_seq") != seq:
                continue
            if (
                write
                and method == "execute_manipulation"
                and reply.get("type") == "rejected"
                and accepted is None
            ):
                raise DispatchRejected(str(reply.get("error", "Rejected")))
            if reply.get("error") or reply.get("type") == "rejected":
                raise RuntimeError(str(reply.get("error", "Rejected")))
            if reply["type"] == "accepted":
                accepted = reply["action_id"]
                if emit is not None:
                    emit(
                        {
                            "event": "accepted",
                            "action_id": accepted,
                            "server_boot_id": self.boot,
                        }
                    )
            elif not write and reply["type"] == "response":
                return reply["result"]
            elif write and reply["type"] == "result":
                if accepted is None or reply["action_id"] != accepted:
                    raise RuntimeError("Uncorrelated action result")
                return {
                    "action_id": accepted,
                    "result": reply["result"],
                    "server_boot_id": self.boot,
                }
        raise TimeoutError("Controller result unknown; no replay")

    def close(self) -> None:
        self.w.close()


def check_idle(
    status: Mapping[str, Any],
    info: Mapping[str, Any],
    require_enabled: bool = True,
    *,
    expected_motor_count: int = 21,
    expected_arm_count: int = 2,
) -> None:
    """Verify the KSystem controller and all arms are healthy, enabled, and idle."""
    if (
        not status.get("controller_available")
        or status.get("actions") != []
        or status.get("total_actions", 0) != 0
        or status.get("actions_truncated")
    ):
        raise RuntimeError("Controller unavailable or busy")
    if status.get("hold_requested") or status.get("cancel_requested"):
        raise RuntimeError("Hold/cancel active")
    if info.get("sensor_stale") is not False or info.get("controller_running") is not False:
        raise RuntimeError("Stale state or moving controller")
    if info.get("body_teach_mode_enabled"):
        raise RuntimeError("Body teach mode active")
    # Stability labels (including warning) are telemetry, not an extra adapter
    # admission threshold. Native KSystem planning/execution owns stability
    # validation using its configured margins and the requested whole-body path.
    valid = info.get("motor_angles_valid", [])
    if len(valid) != expected_motor_count or not all(valid):
        raise RuntimeError("Motor feedback invalid")
    arms = info.get("arms", [])
    if len(arms) != expected_arm_count:
        raise RuntimeError("Missing arm feedback")
    fields = ("faulted", "running", "servo_active", "teach_mode_enabled") + (
        ("disabled",) if require_enabled else ()
    )
    for arm in arms:
        if any(arm.get(k, True) for k in fields):
            raise RuntimeError("Arm disabled, faulted or busy")
