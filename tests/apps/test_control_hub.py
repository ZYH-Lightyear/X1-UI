"""Offline unit & loopback HTTP route tests for ``apps.control_hub``."""

from __future__ import annotations

import ast
import http.client
import json
from pathlib import Path
import threading
import time
from typing import Any
from unittest.mock import Mock, patch

import jsonschema
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from apps.control_hub import (
    CameraHub,
    ControlHubRobot,
    make_server,
    preview_payload,
)
from apps.control_hub import recording
from x1_core.kinematics.grippers import GripperMapper
from x1_core.kinematics.requests import build_cartesian_step_request
from x1_core.profile import load_ksystem_schema, load_profile
from x1_core.protocol.native import NotExecuted
from x1_core.remote.channels import ControlChannel, StateSnapshot
from x1_core.services import resolve_repo_root


REPO_ROOT = resolve_repo_root()
def _forbidden_literals() -> tuple[str, ...]:
    p311 = load_profile("x1_311_v3")
    p106 = load_profile("x1_106_v2")
    ip_prefix = ".".join(p311.direct_host.split(".")[:2]) + "."
    sock_prefix = str(Path(p311.ssh.socket or "").parent) + "/"
    return (
        ip_prefix,
        sock_prefix,
        p106.controller.token_path,
        p311.controller.token_path,
        p106.machine_id,
        p311.machine_id,
        p311.expected_model_digest,
        "wor" + "k/",
    )


def _sample_robot_info() -> dict[str, Any]:
    samples_path = REPO_ROOT / "apps" / "control_hub" / "preview" / "samples.json"
    info = json.loads(samples_path.read_text(encoding="utf-8"))[0]["info"]
    info["sensor_stale"] = False
    info["controller_running"] = False
    info["controller_finished"] = True
    info["motor_angles_valid"] = [True] * 21
    for arm in info["arms"]:
        arm.setdefault("disabled", False)
        arm.setdefault("faulted", False)
        arm.setdefault("teach_mode_enabled", False)
        arm.setdefault("finished", True)
        arm.setdefault("servo_active", False)
        arm.setdefault("servo_braking", False)
    return info


def test_discrete_step_geometry_and_ksystem_schema_compliance() -> None:
    profile = load_profile("x1_311_v3")
    sample = _sample_robot_info()
    exec_schema = load_ksystem_schema()["methods"]["execute_manipulation"]["params"]
    validator = jsonschema.validators.validator_for(exec_schema)(exec_schema)

    parent = sample["arm_base_xquat_in_base"]
    base_rot = R.from_quat(parent[3:])
    for side, idx in (("left", 0), ("right", 1)):
        mapper = GripperMapper(profile.grippers[side])
        ee = sample["arms"][idx]["ee_xquat_in_base"]
        for j, axis in enumerate(("x", "y", "z", "roll", "pitch", "yaw", "grip")):
            for frame, sign in (("world", 1), ("world", -1), ("local", 1), ("local", -1)):
                amount = sign * (40 if j < 3 else (5 if j < 6 else 1))
                result = build_cartesian_step_request(
                    {"arm": side, "axis": axis, "amount": amount, "frame": frame},
                    sample,
                    gripper_mapper=mapper,
                )
                validator.validate(result)
                if axis == "grip":
                    assert result["SetGripperReq"]["angle"] == (100.0 if sign > 0 else 0.0)
                    assert result["SetGripperReq"]["arm_id"] == idx
                    continue
                params = result["XquatMoveReq"]
                assert params["arm_id"] == idx
                assert params["ik_domain"] == "arm_only"
                delta = base_rot.apply(params["target_xyz"]) + parent[:3] - ee[:3]
                expected = np.eye(3)[j % 3] * sign
                if frame == "local":
                    expected = R.from_quat(ee[3:]).apply(expected)
                np.testing.assert_allclose(
                    delta, expected * (0.04 if j < 3 else 0.0), atol=1e-9
                )
                rot = base_rot * R.from_quat(params["target_quat"]) * R.from_quat(ee[3:]).inv()
                np.testing.assert_allclose(
                    rot.as_rotvec(degrees=True),
                    expected * (5.0 if j >= 3 else 0.0),
                    atol=1e-8,
                )


def test_control_hub_robot_channel_isolation_withdrawal_and_scoped_stop() -> None:
    profile = load_profile("x1_311_v3")
    info = _sample_robot_info()
    idle_status = {
        "controller_available": True,
        "actions": [],
        "total_actions": 0,
        "actions_truncated": False,
        "hold_requested": False,
        "cancel_requested": False,
    }

    class FakeNative:
        def __init__(self, **_kw: Any) -> None:
            self.boot = "boot-a"
            self.hello = {"info": {"machine_id": profile.machine_id}}
            self.closed = False

        def request(self, method: str, params: Any = None, **kw: Any) -> Any:
            if method == "get_teleop_profile":
                return {
                    "model_name": profile.model_name,
                    "model_digest": profile.expected_model_digest,
                }
            if method == "get_status":
                return idle_status
            if method == "get_robot_info":
                return info
            if method == "execute_manipulation":
                emit = kw.get("emit")
                if emit:
                    emit({"event": "accepted", "action_id": "42"})
                return {
                    "action_id": "42",
                    "server_boot_id": "boot-a",
                    "result": {
                        "status": 0,
                        "code": "none",
                        "terminal_reason": "target_reached",
                        "resources": [],
                    },
                }
            raise AssertionError(method)

        def close(self) -> None:
            self.closed = True

    connect_order: list[str] = []

    def make_channel(host: str, token: str, role: str, prof: Any) -> ControlChannel:
        connect_order.append(role)
        return ControlChannel(
            host,
            token,
            role,
            prof,
            native_factory=FakeNative,
            heartbeat_interval_s=60.0,
        )

    fake_state = Mock()
    fake_state.read.return_value = StateSnapshot(
        robot_info=info,
        status=idle_status,
        last_sequence_advance_monotonic=time.monotonic(),
    )
    fake_cams = CameraHub(profile)

    hub = ControlHubRobot(
        profile,
        credentials_fn=lambda _p: ("127.0.0.1", "t" * 48),
        channel_factory=make_channel,
        state_feed_factory=lambda *_a: fake_state,
        cameras_factory=lambda _p: fake_cams,
    )
    try:
        conn = hub.connect()
        # Stop channel MUST be reserved before action channel
        assert connect_order == ["stop", "action"]
        session = conn["session"]
        assert hub.connect(session) == {"session": session}
        with pytest.raises(ValueError, match="Another page is already connected"):
            hub.connect("other")

        step_res = hub.step(
            session, {"arm": "left", "axis": "x", "amount": 10, "frame": "world"}
        )
        assert step_res == {"ok": True, "message": "target_reached", "id": "42"}

        # Two-phase before_dispatch withdrawal raises NotExecuted without executing
        with pytest.raises(NotExecuted):
            hub.action.request(
                "step",
                {"arm": "left", "axis": "x", "amount": 10, "frame": "world"},
                write=True,
                expected_boot="boot-a",
                request_builder=hub._build_step_request,
                before_dispatch=lambda: False,
            )

        # Lazy camera subscription startup + shared monitor view
        with patch.object(fake_cams, "stream") as stream_mock, patch(
            "apps.control_hub.server.threading.Thread"
        ) as thread_cls:
            hub.video(session)
            fake_cams.update({"name": "ego", "image": "data:image/jpeg;base64,AA==", "source_age_s": 0.05})
            mon = hub.monitor()
            assert mon["frames"] == {"ego": "data:image/jpeg;base64,AA=="}
            assert [c.kwargs["args"] for c in thread_cls.call_args_list] == [
                ("head",),
                ("hands",),
            ]
            _ = stream_mock

        # Scoped emergency stop
        hub.stop = Mock(healthy=True)
        assert hub.cancel(session)["message"] == "No Control Hub action in progress"
        hub.stop.request.assert_not_called()
        hub.active = {"arm": 1, "id": "99", "cancel": False}
        hub.cancel(session)
        hub.cancel(session)
        hub.stop.request.assert_called_once()
        assert hub.stop.request.call_args.args[1]["arm_id"] == 1
        with pytest.raises(ValueError, match="Reconnect"):
            hub.cancel("wrong-session")
    finally:
        hub.active = None
        hub.close()


def test_control_hub_http_endpoints_and_recording(tmp_path: Path) -> None:
    profile = load_profile("x1_311_v3")
    info = _sample_robot_info()
    idle_status = {
        "controller_available": True,
        "actions": [],
        "hold_requested": False,
        "cancel_requested": False,
    }

    def fake_action_req(*_args: Any, **kw: Any) -> dict[str, Any]:
        on_acc = kw.get("on_accepted")
        if on_acc:
            on_acc({"action_id": "101"})
        return {
            "data": {
                "action_id": "101",
                "server_boot_id": "boot-http",
                "result": {
                    "status": 0,
                    "code": "none",
                    "terminal_reason": "target_reached",
                    "resources": [],
                },
            }
        }

    fake_action = Mock(healthy=True, boot="boot-http")
    fake_action.request.side_effect = fake_action_req
    fake_stop = Mock(healthy=True, boot="boot-http")
    fake_state = Mock()
    fake_state.read.return_value = StateSnapshot(
        robot_info=info,
        status=idle_status,
        last_sequence_advance_monotonic=time.monotonic(),
    )
    fake_cams = Mock()
    fake_cams.read.return_value = {
        "frames": {"ego": "img_e", "left": "img_l", "right": "img_r"},
        "ages": {"ego": 0.1, "left": 0.1, "right": 0.1},
    }

    hub_robot = ControlHubRobot(
        profile,
        credentials_fn=lambda _p: ("127.0.0.1", "k" * 48),
        channel_factory=lambda _h, _t, role, _p: fake_stop if role == "stop" else fake_action,
        state_feed_factory=lambda *_a: fake_state,
        cameras_factory=lambda _p: fake_cams,
    )
    server = make_server(
        profile=profile,
        port=0,
        host="127.0.0.1",
        robot=hub_robot,
        recordings_dir=tmp_path,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_port
    host_hdr = f"127.0.0.1:{port}"

    def request(
        method: str,
        path: str,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            hdrs = {"Host": host_hdr, **(headers or {})}
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    try:
        # Untrusted Host -> 403
        code, _ = request("GET", "/preview", headers={"Host": "evil.example:8787"})
        assert code == 403

        # Static index, /model.bin, non-hardcoded app.js, and path traversal block
        code, html = request("GET", "/")
        assert code == 200 and b"<!doctype html>" in html.lower()
        code, app_js_bytes = request("GET", "/app.js")
        assert code == 200
        app_js_text = app_js_bytes.decode("utf-8")
        for bad in _forbidden_literals():
            assert bad not in app_js_text
        code, model_bin = request("GET", "/model.bin")
        assert code == 200 and len(model_bin) > 100_000
        code, _ = request("GET", "/../server.py")
        assert code == 404

        # /preview returns CSRF key and dynamic profile metadata
        code, raw = request("GET", "/preview")
        assert code == 200
        prev = json.loads(raw)
        key = prev["key"]
        assert prev["machine_id"] == profile.machine_id
        assert prev["model_name"] == profile.model_name
        assert set(prev["frames"]) == {"ego", "left", "right"}
        assert preview_payload()["sequence"] == prev["sequence"]

        # POST without Origin / X-Key -> 403
        code, _ = request("POST", "/connect", b"{}")
        assert code == 403

        auth_headers = {
            "Origin": f"http://{host_hdr}",
            "X-Key": key,
        }

        # /connect -> /state -> /cameras -> /monitor -> /step -> /stop -> /disconnect
        code, raw = request("POST", "/connect", b"{}", auth_headers)
        assert code == 200
        session = json.loads(raw)["session"]
        sess_headers = {**auth_headers, "X-Session": session}

        code, raw = request("GET", "/state", headers={"X-Session": session})
        state_json = json.loads(raw)
        assert code == 200 and state_json["ready"] is True
        assert state_json["machine_id"] == profile.machine_id

        code, raw = request("GET", "/cameras", headers={"X-Session": session})
        assert code == 200 and json.loads(raw)["frames"]["ego"] == "img_e"

        code, raw = request("GET", "/monitor")
        assert code == 200 and json.loads(raw)["frames"]["left"] == "img_l"

        step_body = json.dumps(
            {"arm": "left", "axis": "z", "amount": 10, "frame": "world"}
        ).encode("utf-8")
        code, raw = request("POST", "/step", step_body, sess_headers)
        assert code == 200 and json.loads(raw)["ok"] is True

        code, raw = request("POST", "/stop", b"{}", sess_headers)
        assert code == 200

        # WebM recording start + bad magic rejection + idempotent write + finalize
        code, raw = request("POST", "/record/start", b"", auth_headers)
        assert code == 200
        rec_name = json.loads(raw)["name"]

        code, _ = request(
            "POST",
            "/record/write",
            b"NOT_WEBM",
            {**auth_headers, "X-Recording": rec_name, "X-Offset": "0"},
        )
        assert code == 409

        chunk = b"\x1a\x45\xdf\xa3" + b"\x01\x02\x03\x04"
        code, raw = request(
            "POST",
            "/record/write",
            chunk,
            {**auth_headers, "X-Recording": rec_name, "X-Offset": "0"},
        )
        assert code == 200 and json.loads(raw)["offset"] == len(chunk)
        # Idempotent retry at offset 0 must not duplicate bytes
        assert (
            recording.save(rec_name, 0, chunk, directory=tmp_path, index_async=False)[
                "offset"
            ]
            == len(chunk)
        )
        with patch("apps.control_hub.recording.shutil.which", return_value=None):
            code, raw = request(
                "POST",
                "/record/write",
                b"",
                {
                    **auth_headers,
                    "X-Recording": rec_name,
                    "X-Offset": str(len(chunk)),
                },
            )
        assert code == 200
        final_webm = Path(json.loads(raw)["path"])
        assert final_webm.read_bytes() == chunk

        code, _ = request("POST", "/disconnect", b"{}", sess_headers)
        assert code == 200
    finally:
        server.shutdown()
        server.server_close()
        hub_robot.close()


def test_control_hub_ast_compliance() -> None:
    for path in sorted((REPO_ROOT / "apps" / "control_hub").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        assert "sys.path" not in source, f"sys.path hack in {path}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in {"methods", "integration"}, f"{path}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in {"methods", "integration"}, f"{path}: {node.module}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for bad in _forbidden_literals():
                    assert bad not in node.value, f"Hardcoded {bad!r} in {path}:{node.lineno}"
