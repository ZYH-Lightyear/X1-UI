"""Unit tests for x1_core.remote (importlib.resources bundling, pure-stdlib worker,
0600 SessionStore, RPCStream two-phase dispatch, and capture_head_rgbd).
"""

from __future__ import annotations

import base64
import importlib.resources
import io
import socket
import stat
import sys
import threading
from pathlib import Path
from unittest.mock import patch
import zlib

import numpy as np
from PIL import Image
import pytest

from x1_core.profile import load_profile
from x1_core.protocol.wire import mp_pack, mp_unpack
from x1_core.remote import onboard_worker
from x1_core.remote.ssh import (
    NotExecuted,
    RPCStream,
    SessionStore,
    build_in_memory_worker_python,
    build_worker_ssh_command,
    capture_head_rgbd,
)
from tests.core.test_protocol import (
    _healthy_status_and_info,
    _ws_recv_masked,
    _ws_send_unmasked,
    _ws_server_handshake,
)


def test_zero_hardcoding_across_x1_core_sources() -> None:
    """Audit every Python file in src/x1_core for forbidden hardcoded IPs, sockets, or token paths."""
    forbidden_literals = (
        "192.168.88.30",
        "192.168.80.99",
        "/userdata/manipulation/token",
        "/fcali/manipulation/auth/token",
        "/private/tmp/",
        "robot-106-hq",
        "robot-311-hq",
        "f11c7f2e0989174239458fd713b5ade366df1ae1bcd71ac82c3ab74de8f712d5",
        "49bec1ee079e86ef55d2a95f97cd960da559f3ed4a1a6e0d68836b049beaef67",
    )
    src_root = Path(__file__).resolve().parents[2] / "src" / "x1_core"
    py_files = sorted(src_root.rglob("*.py"))
    assert len(py_files) >= 12
    for path in py_files:
        content = path.read_text(encoding="utf-8")
        for literal in forbidden_literals:
            assert literal not in content, f"Forbidden hardcoded literal {literal!r} found in {path}"


def test_session_store_permissions_and_machine_isolation(tmp_path: Path) -> None:
    store_file = tmp_path / "runtime" / "native-sessions.json"
    store = SessionStore(store_file)

    assert store.load("robot-311-hq", "action") is None
    store.save("robot-311-hq", "action", "boot-1", "sess-abc")
    assert store_file.exists()
    mode = stat.S_IMODE(store_file.stat().st_mode)
    assert mode == 0o600

    loaded = store.load("robot-311-hq", "action")
    assert loaded == {"client_session_id": "sess-abc", "server_boot_id": "boot-1"}

    with pytest.raises(RuntimeError, match="belongs to another machine"):
        store.load("robot-106-hq", "action")
    with pytest.raises(RuntimeError, match="belongs to another machine"):
        store.save("robot-106-hq", "stop", "boot-1", "sess-xyz")


def test_build_worker_ssh_command_parameterizes_both_robots(tmp_path: Path) -> None:
    p106 = load_profile("x1_106_v2", env={})
    p311 = load_profile("x1_311_v3", env={"X1_SSH_SOCKET": ""})

    cmd106 = build_worker_ssh_command(p106, "state")
    assert cmd106[-2] == "root@192.168.88.30"
    assert "-S" in cmd106 and "/private/tmp/x1-roboapi.sock" in cmd106

    # Decompress embedded payload to inspect passed CLI args
    b64_106 = cmd106[-1].split("b64decode('", 1)[1].split("')", 1)[0]
    src106 = zlib.decompress(base64.b64decode(b64_106)).decode("utf-8")
    assert "'--token-path', '/userdata/manipulation/token'" in src106

    cmd311 = build_worker_ssh_command(
        p311,
        "cameras",
        pairs=p311.cameras.pairs["hands"],
        hand=True,
    )
    assert "-S" not in cmd311
    assert cmd311[-2] == "root@192.168.80.99"
    assert "handcam" in cmd311[-1]
    b64_311 = cmd311[-1].split("b64decode('", 1)[1].split("')", 1)[0]
    src311 = zlib.decompress(base64.b64decode(b64_311)).decode("utf-8")
    assert "'--token-path', '/fcali/manipulation/auth/token'" in src311


def test_bundled_onboard_worker_runs_isolated_stdlib_rpc_stream(tmp_path: Path) -> None:
    """Run the actual compressed bundle with python -I (isolated stdlib only!) against a fake KSystem."""
    token_file = tmp_path / "board_token"
    token_file.write_text("0123456789abcdef0123456789abcdef\n", encoding="utf-8")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    port = srv.getsockname()[1]
    status, info = _healthy_status_and_info()
    dispatched_actions = 0

    def fake_board_controller() -> None:
        nonlocal dispatched_actions
        conn, _ = srv.accept()
        with conn:
            _ws_server_handshake(conn)
            _, hraw = _ws_recv_masked(conn)
            hello = mp_unpack(hraw)
            assert hello["token"] == "0123456789abcdef0123456789abcdef"
            _ws_send_unmasked(
                conn,
                mp_pack(
                    {
                        "v": 1,
                        "type": "hello",
                        "server_boot_id": "boot-isolated",
                        "client_session_id": "cs-7",
                        "info": {"machine_id": "robot-311-hq"},
                    }
                ),
            )
            while True:
                try:
                    op, payload = _ws_recv_masked(conn)
                except AssertionError:
                    break
                if op == 0x8:
                    break
                msg = mp_unpack(payload)
                if msg["type"] == "ping":
                    continue
                seq = msg["request_seq"]
                method = msg["method"]
                if method == "get_status":
                    _ws_send_unmasked(
                        conn,
                        mp_pack(
                            {
                                "v": 1,
                                "type": "response",
                                "server_boot_id": "boot-isolated",
                                "request_seq": seq,
                                "result": status,
                            }
                        ),
                    )
                elif method == "get_robot_info":
                    _ws_send_unmasked(
                        conn,
                        mp_pack(
                            {
                                "v": 1,
                                "type": "response",
                                "server_boot_id": "boot-isolated",
                                "request_seq": seq,
                                "result": info,
                            }
                        ),
                    )
                elif method == "execute_manipulation":
                    dispatched_actions += 1
                    _ws_send_unmasked(
                        conn,
                        mp_pack(
                            {
                                "v": 1,
                                "type": "accepted",
                                "server_boot_id": "boot-isolated",
                                "request_seq": seq,
                                "action_id": "act-42",
                            }
                        ),
                    )
                    _ws_send_unmasked(
                        conn,
                        mp_pack(
                            {
                                "v": 1,
                                "type": "result",
                                "server_boot_id": "boot-isolated",
                                "request_seq": seq,
                                "action_id": "act-42",
                                "result": {"status": 0, "stage": "completed"},
                            }
                        ),
                    )
        srv.close()

    threading.Thread(target=fake_board_controller, daemon=True).start()

    code = build_in_memory_worker_python(
        [
            "x1-worker",
            "rpc-stream",
            "--allow-write",
            "--channel",
            "action",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--token-path",
            str(token_file),
        ]
    )
    # -I isolates Python from user site-packages and current working directory!
    stream = RPCStream(
        None,
        "action",
        argv=[sys.executable, "-I", "-B", "-u", "-c", code],
    )
    try:
        assert stream.healthy
        assert stream.boot == "boot-isolated"
        assert stream.session_id == "cs-7"

        # 1. Withdrawn before dispatch via two-phase preflight confirmation
        with pytest.raises(NotExecuted, match="Withdrawn before native dispatch"):
            stream.request(
                "execute_manipulation",
                {"SetGripperReq": {"arm_id": 0, "angle": 100.0, "timeout": 3.0, "check": True}},
                write=True,
                expected_boot="boot-isolated",
                before_dispatch=lambda: False,
            )
        assert dispatched_actions == 0
        assert stream.healthy

        # 2. Committed dispatch succeeds and correlates accepted -> result
        accepted: list[str] = []
        res = stream.request(
            "execute_manipulation",
            {"SetGripperReq": {"arm_id": 0, "angle": 100.0, "timeout": 3.0, "check": True}},
            write=True,
            expected_boot="boot-isolated",
            before_dispatch=lambda: True,
            on_accepted=lambda m: accepted.append(m["action_id"]),
        )
        assert accepted == ["act-42"]
        assert res["data"]["action_id"] == "act-42"
        assert dispatched_actions == 1
    finally:
        stream.close()


def test_capture_age_monotonic_raw_and_head_rgbd_decoding() -> None:
    if hasattr(onboard_worker.time, "CLOCK_MONOTONIC_RAW"):
        now_raw = onboard_worker.time.clock_gettime_ns(onboard_worker.time.CLOCK_MONOTONIC_RAW)
        age = onboard_worker.capture_age_seconds(now_raw - 100_000_000)
        assert 0.08 <= age <= 0.5

    p311 = load_profile("x1_311_v3", env={"X1_SSH_SOCKET": ""})
    img_buf = io.BytesIO()
    Image.new("RGB", (640, 360), color=(20, 80, 180)).save(img_buf, format="JPEG")
    jpg_arr = np.frombuffer(img_buf.getvalue(), dtype=np.uint8)
    mm_arr = np.full((352, 640), 850, dtype=np.uint16)

    npz_buf = io.BytesIO()
    np.savez_compressed(
        npz_buf,
        jpg=jpg_arr,
        mm=mm_arr,
        stamp=1234567890,
        mono_stamp=987654321,
        sync_delta_ns=45000,
        intrinsics=np.array([216.24, 211.43, 324.56, 175.88], dtype=np.float64),
    )

    with patch("x1_core.remote.ssh.subprocess.run") as run_mock:
        run_mock.return_value.returncode = 0
        run_mock.return_value.stdout = npz_buf.getvalue()
        run_mock.return_value.stderr = b""
        cap = capture_head_rgbd(p311)
        assert cap.pair_timestamp_ns == 1234567890
        assert cap.sync_delta_ns == 45000
        assert cap.depth_mm.shape == (352, 640)
        rgb = cap.decode_rgb((448, 252))
        assert rgb.size == (448, 252)

    # Ensure package files are readable through importlib.resources
    pkg = importlib.resources.files("x1_core")
    assert pkg.joinpath("protocol", "wire.py").is_file()
    assert pkg.joinpath("protocol", "native.py").is_file()
    assert pkg.joinpath("remote", "onboard_worker.py").is_file()


def test_feed_streams_json_and_reports_worker_errors() -> None:
    from x1_core.remote.ssh import Feed

    received: list[dict[str, object]] = []
    errors: list[str] = []
    done = threading.Event()
    script = (
        'import json, sys; '
        'print(json.dumps({"kind": "state", "seq": 1}), flush=True); '
        'print(json.dumps({"event": "error", "error": "boom"}), flush=True)'
    )
    feed = Feed(
        [sys.executable, "-u", "-c", script],
        on_data=received.append,
        on_error=lambda err: (errors.append(err), done.set()),
    )
    try:
        assert done.wait(timeout=3.0)
        assert received == [{"kind": "state", "seq": 1}]
        assert errors == ["boom"]
    finally:
        feed.close()

