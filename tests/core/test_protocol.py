"""Unit tests for x1_core.protocol (pure-stdlib AST layering, wire, native, receipts)
and x1_core.remote.channels (emergency cancel zero-preflight invariant, DirectControlPair, StateFeed).
"""

from __future__ import annotations

import ast
import base64
import hashlib
import math
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any
from unittest.mock import patch

import pytest

from x1_core.profile import load_profile
from x1_core.protocol import NotExecuted as ProtocolNotExecuted
from x1_core.protocol.native import DispatchRejected, Native, NotExecuted, check_idle
from x1_core.protocol.receipts import (
    OperatorStop,
    ProtectionStop,
    TerminalCategory,
    check_operator_stop,
    classify_receipt,
    did_execute,
    is_cancelled_execution,
    is_planning_not_executed,
    is_stationary,
    validate_dual_arm_resources,
    verify_correlated_result,
)
from x1_core.protocol.wire import MAX_DEPTH, WS, mp_pack, mp_unpack
from x1_core.remote.channels import (
    ControlChannel,
    DirectControlPair,
    StateFeed,
    read_credentials_over_ssh,
)
from x1_core.remote.ssh import NotExecuted as RemoteNotExecuted


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_protocol_layer_is_strictly_pure_stdlib() -> None:
    """Verify via static AST analysis and isolated python -I subprocess that x1_core.protocol
    has zero imports from x1_core.remote, x1_core.kinematics, x1_core.profile, or third-party packages.
    """
    assert ProtocolNotExecuted is NotExecuted
    assert RemoteNotExecuted is NotExecuted

    protocol_dir = REPO_ROOT / "src" / "x1_core" / "protocol"
    py_files = sorted(protocol_dir.glob("*.py"))
    assert {p.name for p in py_files} == {"__init__.py", "wire.py", "native.py", "receipts.py"}

    stdlib_names = set(sys.stdlib_module_names)
    allowed_internal = {"wire"}  # in-memory SSH bundle fallback alias inside native.py

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top in stdlib_names, (
                        f"Non-stdlib import {alias.name!r} in pure-stdlib {path}"
                    )
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"Relative import forbidden in {path}"
                mod = node.module or ""
                top = mod.split(".", 1)[0]
                if top == "x1_core":
                    assert mod == "x1_core.protocol" or mod.startswith("x1_core.protocol."), (
                        f"Layer violation in {path}: protocol imported {mod!r}"
                    )
                else:
                    assert top in stdlib_names or top in allowed_internal, (
                        f"Non-stdlib import from {mod!r} in pure-stdlib {path}"
                    )

    # Dynamic verification in isolated mode (-I disables site-packages and user site)
    check_code = (
        f"import sys; sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
        "import x1_core.protocol as p; "
        "forbidden = {'numpy', 'scipy', 'PIL', 'x1_core.remote', 'x1_core.kinematics', 'x1_core.profile'}; "
        "loaded_bad = [m for m in sys.modules if m in forbidden or any(m.startswith(f + '.') for f in forbidden)]; "
        "assert not loaded_bad, f'Forbidden modules loaded: {loaded_bad}'; "
        "assert hasattr(p, 'Native') and hasattr(p, 'NotExecuted') and hasattr(p, 'classify_receipt')"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", check_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated pure-stdlib import failed:\n{proc.stderr}"


def _ws_server_handshake(conn: socket.socket) -> None:
    head = b""
    while b"\r\n\r\n" not in head:
        chunk = conn.recv(4096)
        assert chunk
        head += chunk
    headers: dict[str, str] = {}
    for line in head.decode("iso-8859-1").split("\r\n")[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    accept = base64.b64encode(
        hashlib.sha1(
            (headers["sec-websocket-key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")
        ).digest()
    ).decode("ascii")
    resp = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
    )
    conn.sendall(resp.encode("ascii"))


def _ws_recv_masked(conn: socket.socket) -> tuple[int, bytes]:
    b0, b1 = conn.recv(2)
    opcode = b0 & 0x0F
    assert b1 & 0x80  # Client frames must be masked per RFC 6455
    size = b1 & 0x7F
    if size == 126:
        size = struct.unpack(">H", conn.recv(2))[0]
    elif size == 127:
        size = struct.unpack(">Q", conn.recv(8))[0]
    mask = conn.recv(4)
    raw = bytearray()
    while len(raw) < size:
        part = conn.recv(size - len(raw))
        assert part
        raw.extend(part)
    payload = bytes(v ^ mask[i % 4] for i, v in enumerate(raw))
    return opcode, payload


def _ws_send_unmasked(conn: socket.socket, payload: bytes, *, opcode: int = 0x2, fin: bool = True) -> None:
    b0 = (0x80 if fin else 0x00) | opcode
    n = len(payload)
    if n < 126:
        head = bytes([b0, n])
    elif n <= 0xFFFF:
        head = bytes([b0, 126]) + struct.pack(">H", n)
    else:
        head = bytes([b0, 127]) + struct.pack(">Q", n)
    conn.sendall(head + payload)


def test_msgpack_roundtrip_and_strict_rejections() -> None:
    sample = {
        "none": None,
        "bools": [True, False],
        "ints": [0, 127, 128, 255, 65535, 2**40, -1, -32, -33, -32000, -(2**40)],
        "float": 3.141592653589793,
        "str": "robot-311-hq/操控",
        "long_str": "x" * 300,
        "bin": b"\x00\x01\xfe\xff" * 80,
    }
    packed = mp_pack(sample)
    assert mp_unpack(packed) == sample

    for bad_float in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="Non-finite"):
            mp_pack(bad_float)

    with pytest.raises(ValueError, match="Non-finite"):
        mp_unpack(b"\xcb" + struct.pack(">d", float("nan")))

    with pytest.raises(ValueError, match="Trailing bytes"):
        mp_unpack(mp_pack({"a": 1}) + b"\x00")

    dup_map = bytes([0x82, 0xA1]) + b"k" + bytes([0x01, 0xA1]) + b"k" + bytes([0x02])
    with pytest.raises(ValueError, match="Duplicate MessagePack map key"):
        mp_unpack(dup_map)

    nested: Any = 1
    for _ in range(MAX_DEPTH + 2):
        nested = [nested]
    with pytest.raises(ValueError, match="nesting exceeds limit"):
        mp_pack(nested)


def test_ws_fragments_and_ping_pong() -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    received_pong: list[bytes] = []

    def server_thread() -> None:
        conn, _ = srv.accept()
        with conn:
            _ws_server_handshake(conn)
            op, data = _ws_recv_masked(conn)
            assert op == 0x2 and data == b"hello"
            _ws_send_unmasked(conn, b"hb", opcode=0x9, fin=True)
            pong_op, pong_payload = _ws_recv_masked(conn)
            if pong_op == 0xA:
                received_pong.append(pong_payload)
            _ws_send_unmasked(conn, b"part1-", opcode=0x2, fin=False)
            _ws_send_unmasked(conn, b"part2", opcode=0x0, fin=True)
        srv.close()

    t = threading.Thread(target=server_thread, daemon=True)
    t.start()
    ws = WS("127.0.0.1", port, timeout=3.0, path="/manipulation/v1")
    try:
        ws.send_binary(b"hello")
        assert ws.recv() == b"part1-part2"
        t.join(timeout=2.0)
        assert received_pong == [b"hb"]
    finally:
        ws.close()


def test_native_client_heartbeat_correlation_and_rejection() -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    port = srv.getsockname()[1]
    pings_seen = 0

    def fake_ksystem() -> None:
        nonlocal pings_seen
        conn, _ = srv.accept()
        with conn:
            _ws_server_handshake(conn)
            _, raw_hello = _ws_recv_masked(conn)
            hello = mp_unpack(raw_hello)
            assert hello["token"] == "secret-token-value-1234567890123456"
            _ws_send_unmasked(
                conn,
                mp_pack(
                    {
                        "v": 1,
                        "type": "hello",
                        "server_boot_id": "boot-311",
                        "client_session_id": "sess-1",
                        "info": {"machine_id": "robot-311-hq"},
                    }
                ),
            )
            while True:
                op, payload = _ws_recv_masked(conn)
                if op == 0x8:
                    break
                msg = mp_unpack(payload)
                if msg["type"] == "ping":
                    pings_seen += 1
                    continue
                seq = msg["request_seq"]
                assert int(seq) > 1_000_000_000_000  # Nanosecond request_seq
                if msg["method"] == "get_status":
                    _ws_send_unmasked(
                        conn,
                        mp_pack(
                            {
                                "v": 1,
                                "type": "response",
                                "server_boot_id": "boot-311",
                                "request_seq": seq,
                                "result": {"controller_available": True},
                            }
                        ),
                    )
                elif msg["method"] == "execute_manipulation":
                    if msg["params"].get("reject_me"):
                        _ws_send_unmasked(
                            conn,
                            mp_pack(
                                {
                                    "v": 1,
                                    "type": "rejected",
                                    "server_boot_id": "boot-311",
                                    "request_seq": seq,
                                    "error": "busy_resource",
                                }
                            ),
                        )
                        continue
                    _ws_send_unmasked(
                        conn,
                        mp_pack(
                            {
                                "v": 1,
                                "type": "accepted",
                                "server_boot_id": "boot-311",
                                "request_seq": seq,
                                "action_id": "act-99",
                            }
                        ),
                    )
                    time.sleep(0.6)
                    _, maybe_ping = _ws_recv_masked(conn)
                    pmsg = mp_unpack(maybe_ping)
                    if pmsg["type"] == "ping":
                        pings_seen += 1
                    _ws_send_unmasked(
                        conn,
                        mp_pack(
                            {
                                "v": 1,
                                "type": "result",
                                "server_boot_id": "boot-311",
                                "request_seq": seq,
                                "action_id": "act-99",
                                "result": {"status": 0, "stage": "completed"},
                            }
                        ),
                    )
        srv.close()

    threading.Thread(target=fake_ksystem, daemon=True).start()
    client = Native(
        host="127.0.0.1",
        port=port,
        token="secret-token-value-1234567890123456",
    )
    try:
        assert client.boot == "boot-311"
        st = client.request("get_status")
        assert st == {"controller_available": True}

        with pytest.raises(DispatchRejected, match="busy_resource"):
            client.request("execute_manipulation", {"reject_me": True}, write=True)

        accepted_events: list[dict[str, Any]] = []
        out = client.request(
            "execute_manipulation",
            {"SetGripperReq": {"arm_id": 0}},
            write=True,
            timeout=3.0,
            emit=accepted_events.append,
        )
        assert accepted_events == [
            {"event": "accepted", "action_id": "act-99", "server_boot_id": "boot-311"}
        ]
        assert out["action_id"] == "act-99"
        assert pings_seen >= 2
    finally:
        client.close()


def _healthy_status_and_info() -> tuple[dict[str, Any], dict[str, Any]]:
    status = {
        "controller_available": True,
        "actions": [],
        "total_actions": 0,
        "actions_truncated": False,
        "hold_requested": False,
        "cancel_requested": False,
    }
    arm = {
        "faulted": False,
        "disabled": False,
        "running": False,
        "finished": True,
        "servo_active": False,
        "servo_braking": False,
        "teach_mode_enabled": False,
    }
    info = {
        "sensor_sequence": 101,
        "sensor_stale": False,
        "controller_running": False,
        "controller_finished": True,
        "body_teach_mode_enabled": False,
        "motor_angles_valid": [True] * 21,
        "arms": [dict(arm), dict(arm)],
    }
    return status, info


def test_check_idle_and_stationary_invariants() -> None:
    status, info = _healthy_status_and_info()
    check_idle(status, info)
    assert is_stationary(status, info) is True

    disabled_info = {**info, "arms": [{**info["arms"][0], "disabled": True}, dict(info["arms"][1])]}
    with pytest.raises(RuntimeError, match="Arm disabled"):
        check_idle(status, disabled_info, require_enabled=True)
    check_idle(status, disabled_info, require_enabled=False)

    with pytest.raises(RuntimeError, match="Stale state"):
        check_idle(status, {**info, "sensor_stale": True})

    with pytest.raises(OperatorStop):
        check_operator_stop({**status, "hold_requested": True})
    with pytest.raises(RuntimeError, match="Hold/cancel active"):
        check_idle({**status, "cancel_requested": True}, info)


def test_emergency_cancel_never_blocks_on_preflight_queries() -> None:
    """Verify stop_channel.request('cancel', ...) immediately dispatches cancel with zero
    get_status / get_robot_info queries even under default preflight_idle=True or degraded telemetry.
    """
    p311 = load_profile("x1_311_v3", env={"X1_SSH_SOCKET": ""})
    degrade_telemetry = False
    recorded_calls: list[tuple[str, bool]] = []

    class EmergencyFakeNative:
        def __init__(self, *, host: str, port: int, ws_path: str, token: str) -> None:
            self.boot = "boot-emergency"
            self.hello = {"info": {"machine_id": p311.machine_id}}

        def request(self, method: str, params: Any = None, write: bool = False, **kw: Any) -> Any:
            recorded_calls.append((method, write))
            if method in ("get_status", "get_robot_info"):
                if degrade_telemetry:
                    raise RuntimeError("Telemetry degraded during active fault")
                return _healthy_status_and_info()[0 if method == "get_status" else 1]
            if method == "cancel":
                return {"action_id": "999", "result": {"status": 2}, "server_boot_id": self.boot}
            raise AssertionError(f"Unexpected call {method}")

        def close(self) -> None:
            pass

    stop_ch = ControlChannel(
        "127.0.0.1",
        "t" * 48,
        "stop",
        p311,
        native_factory=EmergencyFakeNative,  # type: ignore[arg-type]
        heartbeat_interval_s=60.0,  # prevent background heartbeat during call assertion
    )
    try:
        recorded_calls.clear()
        degrade_telemetry = True

        # Default preflight_idle=True on ControlChannel.request('cancel', ...)
        res1 = stop_ch.request(
            "cancel",
            {"reason": "emergency_stop", "arm_id": 1},
            write=True,
            expected_boot="boot-emergency",
        )
        assert res1["data"]["action_id"] == "999"
        assert recorded_calls == [("cancel", True)]

        # Even if caller passes preflight_idle=True and before_dispatch=lambda: False, cancel MUST fire
        recorded_calls.clear()
        res2 = stop_ch.request(
            "cancel",
            {"reason": "emergency_stop", "arm_id": None},
            write=True,
            expected_boot="boot-emergency",
            preflight_idle=True,
            before_dispatch=lambda: False,
        )
        assert res2["data"]["action_id"] == "999"
        assert recorded_calls == [("cancel", True)]
    finally:
        stop_ch.close()


def test_control_channels_and_state_feed_with_profile_verification() -> None:
    p311 = load_profile("x1_311_v3", env={"X1_SSH_SOCKET": ""})
    status, info = _healthy_status_and_info()

    class FakeNative:
        def __init__(self, *, host: str, port: int, ws_path: str, token: str) -> None:
            self.host = host
            self.port = port
            self.token = token
            self.boot = "boot-v3"
            self.hello = {"info": {"machine_id": p311.machine_id}}
            self.closed = False
            self.calls: list[tuple[str, bool]] = []

        def request(self, method: str, params: Any = None, write: bool = False, **kw: Any) -> Any:
            self.calls.append((method, write))
            if method == "get_teleop_profile":
                return {
                    "model_name": p311.model_name,
                    "model_digest": p311.expected_model_digest,
                }
            if method == "get_status":
                return status
            if method == "get_robot_info":
                return info
            if method == "execute_manipulation":
                return {"action_id": "77", "result": {"status": 0}, "server_boot_id": self.boot}
            if method == "cancel":
                return {"action_id": "77", "result": {"status": 2}, "server_boot_id": self.boot}
            raise AssertionError(f"Unexpected method {method}")

        def close(self) -> None:
            self.closed = True

    with patch("x1_core.remote.channels.subprocess.run") as run_mock:
        run_mock.return_value.returncode = 0
        run_mock.return_value.stdout = b"a" * 48 + b"\n"
        host, tok = read_credentials_over_ssh(p311)
        assert host == "192.168.80.99"
        assert tok == "a" * 48
        sent_argv = run_mock.call_args.args[0]
        assert sent_argv[-1] == "cat /fcali/manipulation/auth/token"

    pair = DirectControlPair(
        p311,
        host="127.0.0.1",
        token="a" * 48,
        native_factory=FakeNative,  # type: ignore[arg-type]
    )
    try:
        with pytest.raises(NotExecuted, match="Withdrawn"):
            pair.execute(
                {"SetGripperReq": {"arm_id": 0}},
                before_dispatch=lambda: False,
            )
        assert pair.action.healthy is True

        res = pair.execute(
            {"SetGripperReq": {"arm_id": 0}},
            before_dispatch=lambda: True,
        )
        assert res["data"]["action_id"] == "77"

        pair.stop.close()
        with pytest.raises(RuntimeError, match="Reserved Stop channel unavailable"):
            pair.execute({"SetGripperReq": {"arm_id": 0}})
    finally:
        pair.close()

    class WrongDigestNative(FakeNative):
        def request(self, method: str, params: Any = None, write: bool = False, **kw: Any) -> Any:
            if method == "get_teleop_profile":
                return {"model_name": p311.model_name, "model_digest": "0" * 64}
            return super().request(method, params, write=write, **kw)

    with pytest.raises(RuntimeError, match="Unexpected X1 model/digest"):
        ControlChannel("127.0.0.1", "a" * 48, "action", p311, native_factory=WrongDigestNative)  # type: ignore[arg-type]

    feed = StateFeed(
        "127.0.0.1",
        "a" * 48,
        p311,
        expected_boot="boot-v3",
        native_factory=FakeNative,  # type: ignore[arg-type]
    )
    try:
        snap = feed.read()
        assert snap.robot_info["sensor_sequence"] == 101
        assert snap.age_s >= 0.0
    finally:
        feed.close()


def test_receipts_classifier_categories() -> None:
    # 1. Planning rejected (zero rows executed)
    plan_rej = {
        "status": 1,
        "stage": "terminal_validation",
        "code": "target_unreachable",
        "terminal_reason": "failed",
        "execution_ids": [],
        "execution_lineage_truncated": False,
        "resources": [],
    }
    assert is_planning_not_executed(plan_rej) is True
    out_plan = classify_receipt(plan_rej)
    assert out_plan.category == TerminalCategory.PLANNING_REJECTED
    assert out_plan.executed is False
    assert out_plan.ok is False

    # 2. Force-stop settled mid-trajectory (NOT COMPLETED / ok=False!)
    force_settled_res = {
        "status": 0,
        "stage": "completed",
        "code": "none",
        "completion_policy": "force_stop_settled",
        "execution_ids": ["e_force"],
        "resources": [
            {
                "resource": "left_arm",
                "status": 0,
                "stage": "completed",
                "code": "none",
                "target_reached": False,
                "stopped_by_force": True,
                "terminal_reason": "force_threshold_reached",
            },
            {
                "resource": "right_arm",
                "status": 0,
                "stage": "completed",
                "code": "none",
                "target_reached": True,
            },
        ],
    }
    assert validate_dual_arm_resources(force_settled_res) == ["left_arm"]
    out_force_settled = classify_receipt(force_settled_res)
    assert out_force_settled.category == TerminalCategory.FORCE_STOP_SETTLED
    assert out_force_settled.ok is False
    assert out_force_settled.executed is True
    assert out_force_settled.target_reached is False
    assert out_force_settled.force_contacts == ("left_arm",)
    assert out_force_settled.protection_resources == ()
    assert out_force_settled.reason == "force_threshold_reached"

    # 2b. Force stop WITHOUT force_stop_settled completion_policy -> PROTECTIVE_STOP
    unpermitted_force_res = {**force_settled_res, "completion_policy": "settled"}
    with pytest.raises(ProtectionStop):
        validate_dual_arm_resources(unpermitted_force_res)
    out_unpermitted_force = classify_receipt(unpermitted_force_res)
    assert out_unpermitted_force.category == TerminalCategory.PROTECTIVE_STOP
    assert out_unpermitted_force.ok is False
    assert out_unpermitted_force.protection_resources == ("left_arm",)

    # 3. Protective stop (hard contact / fault)
    prot_res = {
        "status": 1,
        "stage": "execution",
        "execution_ids": ["e1"],
        "resources": [
            {
                "resource": "left_arm",
                "status": 1,
                "stage": "failed",
                "stopped_by_force": True,
                "contact_detected": True,
                "terminal_reason": "contact_stop",
            },
            {
                "resource": "right_arm",
                "status": 0,
                "stage": "completed",
                "target_reached": True,
            },
        ],
    }
    with pytest.raises(ProtectionStop):
        validate_dual_arm_resources(prot_res)
    out_prot = classify_receipt(prot_res)
    assert out_prot.category == TerminalCategory.PROTECTIVE_STOP
    assert out_prot.protection_resources == ("left_arm",)
    assert out_prot.ok is False

    # 4. Best-effort settled with residual (ok=True)
    settled_logs: list[dict[str, Any]] = []
    settled_res = {
        "status": 0,
        "stage": "completed",
        "execution_ids": ["e2"],
        "resources": [
            {
                "resource": "left_arm",
                "status": 0,
                "stage": "completed",
                "target_reached": False,
                "terminal_reason": "best_effort_settled",
                "position_error_m": 0.004,
                "tcp": {"settled": True, "target_error": 0.004},
            },
            {
                "resource": "right_arm",
                "status": 0,
                "stage": "completed",
                "target_reached": True,
            },
        ],
    }
    assert validate_dual_arm_resources(settled_res, settled_logs.append) == []
    assert len(settled_logs) == 1 and settled_logs[0]["resource"] == "left_arm"
    out_settled = classify_receipt(settled_res)
    assert out_settled.category == TerminalCategory.BEST_EFFORT_SETTLED
    assert out_settled.ok is True
    assert out_settled.settled_with_residual == ("left_arm",)

    # 5. Clean dual-arm COMPLETED (ok=True, target_reached=True)
    completed_res = {
        "status": 0,
        "stage": "completed",
        "terminal_reason": "target_reached",
        "execution_ids": ["e_done"],
        "resources": [
            {"resource": "left_arm", "status": 0, "stage": "completed", "target_reached": True},
            {"resource": "right_arm", "status": 0, "stage": "completed", "target_reached": True},
        ],
    }
    assert validate_dual_arm_resources(completed_res) == []
    out_completed = classify_receipt(completed_res)
    assert out_completed.category == TerminalCategory.COMPLETED
    assert out_completed.ok is True
    assert out_completed.executed is True
    assert out_completed.target_reached is True

    # 6. Cancelled execution
    cancel_res = {
        "status": 2,
        "stage": "execution",
        "code": "cancelled",
        "terminal_reason": "cancelled",
        "execution_ids": ["e3"],
        "resources": [{"resource": "left_arm", "status": 2, "code": "cancelled"}],
    }
    assert is_cancelled_execution(cancel_res) is True
    assert classify_receipt(cancel_res).category == TerminalCategory.CANCELLED

    # 7. Gripper did_execute without execution_ids
    grip_pkt = {"SetGripperReq": {"arm_id": 0, "angle": 100.0}}
    grip_res = {
        "status": 0,
        "stage": "completed",
        "execution_ids": [],
        "resources": [{"resource": "left_gripper", "stage": "completed", "actual_position": 99.5}],
    }
    assert did_execute(grip_pkt, grip_res) is True
    out_grip = classify_receipt(
        {"action_id": "g1", "server_boot_id": "b1", "result": grip_res},
        request_packet=grip_pkt,
    )
    assert out_grip.category == TerminalCategory.COMPLETED
    assert out_grip.executed is True
    assert out_grip.ok is True

    # 8. Correlation verification
    verified = verify_correlated_result(
        "g1",
        "b1",
        {"action_id": "g1", "server_boot_id": "b1", "result": {**grip_res, "action_id": "g1"}},
    )
    assert verified["action_id"] == "g1"
    with pytest.raises(RuntimeError, match="Uncorrelated"):
        verify_correlated_result(
            "g1",
            "b1",
            {"action_id": "g2", "server_boot_id": "b1", "result": {**grip_res, "action_id": "g2"}},
        )
