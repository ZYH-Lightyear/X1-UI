"""Unit tests for x1_core.protocol (wire, native, channels, receipts)."""

from __future__ import annotations

import base64
import hashlib
import math
import socket
import struct
import threading
import time
from typing import Any
from unittest.mock import patch

import pytest

from x1_core.profile import load_profile
from x1_core.protocol.channels import (
    ControlChannel,
    DirectControlPair,
    StateFeed,
    read_credentials_over_ssh,
)
from x1_core.protocol.native import DispatchRejected, Native, check_idle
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
from x1_core.remote.ssh import NotExecuted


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

    # Non-finite float64 on wire
    with pytest.raises(ValueError, match="Non-finite"):
        mp_unpack(b"\xcb" + struct.pack(">d", float("nan")))

    # Trailing bytes rejected
    with pytest.raises(ValueError, match="Trailing bytes"):
        mp_unpack(mp_pack({"a": 1}) + b"\x00")

    # Duplicate map key rejected
    dup_map = bytes([0x82, 0xA1]) + b"k" + bytes([0x01, 0xA1]) + b"k" + bytes([0x02])
    with pytest.raises(ValueError, match="Duplicate MessagePack map key"):
        mp_unpack(dup_map)

    # Max nesting depth rejected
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
            # Send ping, then fragmented binary reply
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
                    # Wait >0.55s without frames to trigger heartbeat ping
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

    # Disabled arm rejected by default, permitted for EnableArmReq preflight
    disabled_info = {**info, "arms": [{**info["arms"][0], "disabled": True}, dict(info["arms"][1])]}
    with pytest.raises(RuntimeError, match="Arm disabled"):
        check_idle(status, disabled_info, require_enabled=True)
    check_idle(status, disabled_info, require_enabled=False)

    # Stale sensor rejected
    with pytest.raises(RuntimeError, match="Stale state"):
        check_idle(status, {**info, "sensor_stale": True})

    # Hold requested raises OperatorStop in check_operator_stop and RuntimeError in check_idle
    with pytest.raises(OperatorStop):
        check_operator_stop({**status, "hold_requested": True})
    with pytest.raises(RuntimeError, match="Hold/cancel active"):
        check_idle({**status, "cancel_requested": True}, info)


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

    with patch("x1_core.protocol.channels.subprocess.run") as run_mock:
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
        # Withdrawal via before_dispatch raises NotExecuted without closing channel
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

        # If stop channel dies, action dispatch is refused
        pair.stop.close()
        with pytest.raises(RuntimeError, match="Reserved Stop channel unavailable"):
            pair.execute({"SetGripperReq": {"arm_id": 0}})
    finally:
        pair.close()

    # Wrong model_digest must be rejected on connect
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

    # 2. Protective stop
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

    # 3. Best-effort settled with residual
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

    # 4. Cancelled execution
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

    # 5. Gripper did_execute without execution_ids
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

    # 6. Correlation verification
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
