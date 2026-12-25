"""Lean, high-signal unit tests for ``methods.roboapi`` (protocol, math, HTTP, console, plugin, recorder)."""

from __future__ import annotations

import base64
from contextlib import contextmanager
import copy
import csv
import io
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import httpx
import jsonschema
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from methods.roboapi._sdk_compat import (
    DualActionChunk,
    DualRobotClient,
    DualRunBase,
    OpenAIChatPolicyClientBase,
    TaskArchive,
    decode_observation,
    encode_dual_observation,
)
from methods.roboapi.backend import Backend, NotReady
from methods.roboapi.server import make_server
from methods.roboapi import single_arm as single
from methods.roboapi.task_execution import TaskBackend
from methods.roboapi.task_recording import TaskRecorder, _resolve_ffmpeg_exe
from methods.roboapi.x1_console import X1DualRun, X1PolicyClient
from x1_core.kinematics.grippers import GripperMapper
from x1_core.kinematics.transforms import (
    FrameMapper,
    pose9_to_matrix,
    pose_to_matrix,
)
from x1_core.profile import GripperConfig, RobotProfile, load_ksystem_schema, load_profile
from x1_core.protocol.native import Native, NotExecuted, check_idle
from x1_core.protocol.wire import WS, mp_pack, mp_unpack
from x1_core.remote.onboard_worker import capture_age_seconds
from x1_core.remote.ssh import RPCStream, SSHControlChannels


FIXTURE_STATUS_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "robot_106_final_status.json"


def _profile() -> RobotProfile:
    return load_profile("x1_106_v2")


def _snapshot(prof: RobotProfile | None = None) -> dict:
    p = prof if prof is not None else _profile()
    d = json.loads(FIXTURE_STATUS_PATH.read_text(encoding="utf-8"))
    d.update(
        kind="state",
        machine_id=p.machine_id,
        model_name=p.model_name,
        model_digest=p.expected_model_digest,
    )
    return d


def _observation(backend: Backend) -> dict:
    d = _snapshot(backend.profile)
    backend.update(d)
    buf = io.BytesIO()
    Image.new("RGB", (8, 6), (1, 2, 3)).save(buf, format="PNG")
    image = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    for idx, name in enumerate(("ego", "left", "right")):
        backend.update(
            {
                "kind": "camera",
                "name": name,
                "image": image,
                "source_age_s": 0.01,
                "capture_seq": idx + 1,
            }
        )
    return d


def _actions(prof: RobotProfile, info: dict, rows: int = 2) -> dict:
    body: dict[str, list[list[float]]] = {}
    for idx, side in enumerate(("left", "right")):
        p = FrameMapper(prof.arms[side]).observe(info["arms"][idx]["ee_xquat_in_base"])
        body[side + "_arm"] = [p[:] for _ in range(rows)]
        body[side + "_gripper"] = [[0.25] for _ in range(rows)]
    return body


@contextmanager
def _http_server(backend, allow_motion: bool = False):
    s = make_server(backend, 0, allow_motion)
    thread = threading.Thread(target=s.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{s.server_port}"
    finally:
        s.shutdown()
        s.server_close()
        thread.join(2.0)


class GeometryAndClockTests(unittest.TestCase):
    def test_camera_age_uses_raw_clock_not_adjusted_monotonic(self) -> None:
        with (
            patch("x1_core.remote.onboard_worker.time.clock_gettime_ns", return_value=2_000_000_000) as raw,
            patch("x1_core.remote.onboard_worker.time.monotonic_ns", return_value=3_500_000_000) as adjusted,
            patch("x1_core.remote.onboard_worker.time.CLOCK_MONOTONIC_RAW", 4, create=True),
        ):
            self.assertAlmostEqual(capture_age_seconds(1_960_000_000), 0.04)
            raw.assert_called_once_with(4)
            adjusted.assert_not_called()

    def test_flange_roundtrip_rot6d_and_gripper_mapping(self) -> None:
        p = _profile()
        info = _snapshot(p)["robot_info"]
        for idx, side in enumerate(("left", "right")):
            f = FrameMapper(p.arms[side])
            source = info["arms"][idx]["ee_xquat_in_base"]
            actual = f.observe(source)
            np.testing.assert_allclose(
                pose_to_matrix(f.target(actual)),
                pose_to_matrix(source),
                atol=1e-12,
            )

        rot90 = [0.1, 0.2, 0.3, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0]
        np.testing.assert_allclose(
            pose9_to_matrix(rot90)[:3, :3],
            Rotation.from_euler("z", 90.0, degrees=True).as_matrix(),
            atol=1e-12,
        )

        gm = GripperMapper(GripperConfig(arm_id=0, native_values=(0.0, 100.0), openings=(0.0, 1.0), unit="test"))
        self.assertEqual(gm.observe(-0.2), 0.0)
        self.assertEqual(gm.observe(100.02), 1.0)
        self.assertAlmostEqual(gm.observe(gm.target(0.35)), 0.35)


class ProtocolAndChannelsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.streams: list[RPCStream] = []

    def tearDown(self) -> None:
        for s in self.streams:
            s.close()
        self.tmp.cleanup()

    def _stream(self, channel: str) -> RPCStream:
        source = f"""
import time, os
from pathlib import Path
import x1_core.remote.onboard_worker as worker
root = Path({str(self.root)!r})
class FakeNative:
    def __init__(self, *a, **kw):
        self.boot = 'test-boot'
        self.hello = {{'client_session_id': 'sess-' + {channel!r}}}
        with (root / 'opens').open('a') as f:
            f.write({channel!r} + '\\n')
    def request(self, method, params=None, write=False, timeout=10, emit=None):
        if method == 'execute_manipulation':
            emit({{'event': 'accepted', 'action_id': '1', 'server_boot_id': self.boot}})
            (root / 'active').write_text('yes')
            while not (root / 'cancelled').exists():
                time.sleep(0.01)
            return {{'action_id': '1', 'result': {{'status': 2}}, 'server_boot_id': self.boot}}
        if method == 'cancel':
            (root / 'cancelled').write_text('yes')
        return {{'method': method, 'controller_running': False}}
    def close(self):
        pass
worker._open_native = lambda **kw: FakeNative()
worker.check_idle = lambda *a, **k: None
worker.rpc_stream_loop(
    {channel!r},
    host='127.0.0.1',
    port=8990,
    ws_path='/manipulation/v1',
    token_path='/fake',
    allowed_variants=worker.DEFAULT_ALLOWED_VARIANTS,
    motor_count=21,
)
"""
        s = RPCStream(None, channel, argv=[sys.executable, "-u", "-c", source], startup_timeout=3.0)
        self.streams.append(s)
        return s

    def test_idle_wait_heartbeats_without_replaying_action(self) -> None:
        client, server = socket.socketpair()
        client.settimeout(0.15)
        server.settimeout(2.0)
        n = Native.__new__(Native)
        n.boot = "offline-test"
        n.seq = 0
        n.max_message_bytes = 2 * 1024 * 1024
        n.w = WS.__new__(WS)
        n.w.sock = client
        n.w._buffer = b""
        n.w._closed = False
        n.w.max_message_bytes = 2 * 1024 * 1024
        received: list[dict] = []

        def take(count: int) -> bytes:
            data = b""
            while len(data) < count:
                part = server.recv(count - len(data))
                if not part:
                    raise EOFError
                data += part
            return data

        def read() -> dict:
            _, b1 = take(2)
            size = b1 & 127
            if size == 126:
                size = struct.unpack(">H", take(2))[0]
            mask = take(4)
            payload = take(size)
            return mp_unpack(bytes(x ^ mask[i % 4] for i, x in enumerate(payload)))

        def send(value: dict) -> None:
            data = mp_pack(value)
            server.sendall(bytes([0x82, len(data)]) + data)

        def serve() -> None:
            req = read()
            received.append(req)
            base = {"server_boot_id": n.boot, "request_seq": req["request_seq"], "action_id": "1"}
            send(dict(base, type="accepted"))
            start = time.monotonic()
            while time.monotonic() - start < 0.6:
                received.append(read())
            send(dict(base, type="result", result={"status": 0}))

        thread = threading.Thread(target=serve)
        thread.start()
        try:
            res = n.request("execute_manipulation", {"test": True}, write=True, timeout=2.0)
            self.assertEqual(res["result"]["status"], 0)
            self.assertEqual(sum(x["type"] == "call" for x in received), 1)
            self.assertGreaterEqual(sum(x["type"] == "ping" for x in received), 2)
        finally:
            thread.join(3.0)
            client.close()
            server.close()

    def test_stop_channel_cancels_during_blocked_action_and_requires_healthy_stop(self) -> None:
        pool = SSHControlChannels.__new__(SSHControlChannels)
        pool.stop = self._stream("stop")
        pool.action = self._stream("action")
        result: list[dict] = []

        t = threading.Thread(
            target=lambda: result.append(
                pool.request(
                    "execute_manipulation",
                    {"DualFollowXquatTrajectoryReq": {}},
                    write=True,
                    expected_boot="test-boot",
                    timeout=3.0,
                )
            )
        )
        t.start()
        deadline = time.monotonic() + 2.0
        while not (self.root / "active").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        stopped = pool.request("cancel", {}, write=True, expected_boot="test-boot", timeout=2.0)
        t.join(3.0)
        self.assertEqual(stopped["data"]["method"], "cancel")
        self.assertEqual(result[0]["data"]["result"]["status"], 2)

        pool.stop.close()
        with self.assertRaisesRegex(RuntimeError, "Stop channel"):
            pool.request("execute_manipulation", {}, write=True, expected_boot="test-boot")

    def test_warning_stability_does_not_block_check_idle(self) -> None:
        status = {"controller_available": True, "actions": []}
        info = {
            "sensor_stale": False,
            "controller_running": False,
            "stability_status": "warning",
            "motor_angles_valid": [True] * 21,
            "arms": [
                {k: False for k in ("faulted", "running", "servo_active", "teach_mode_enabled", "disabled")}
                for _ in range(2)
            ],
        }
        check_idle(status, info)


class BackendHTTPAndTaskExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.p = _profile()
        self.b = TaskBackend(self.p, self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _result(self) -> dict:
        return {
            "status": 0,
            "resources": [
                {
                    "resource": a,
                    "status": 0,
                    "stage": "completed",
                    "target_reached": True,
                    "stopped_by_force": False,
                    "contact_detected": False,
                    "current_limit_reached": False,
                }
                for a in ("left_arm", "right_arm")
            ],
        }

    def test_observation_staleness_and_identity_guards(self) -> None:
        with self.assertRaises(NotReady):
            self.b.observe()
        d = _observation(self.b)
        out = decode_observation(self.b.observe())
        self.assertEqual(len(out["state_eepose"]), 20)
        self.assertEqual(out["camera_left"].shape, (6, 8, 3))

        d_other = copy.deepcopy(d)
        d_other["machine_id"] = "other-machine"
        self.b.update(d_other)
        self.assertEqual(self.b.info()["control_state"], "stopped")

    def test_http_423_motion_lock_and_403_origin_guard(self) -> None:
        with _http_server(self.b, allow_motion=False) as url, httpx.Client(trust_env=False) as client:
            for path in ("start", "home", "stop", "actions"):
                self.assertEqual(client.post(f"{url}/v1/{path}", json={}).status_code, 423)
            self.assertEqual(
                client.get(f"{url}/v1/info", headers={"Origin": "https://example.com"}).status_code,
                403,
            )

    def test_observation_to_action_pipeline_and_schema_compliance(self) -> None:
        self.b.controls = SimpleNamespace(
            action=SimpleNamespace(healthy=True),
            stop=SimpleNamespace(healthy=True),
            diagnostics=lambda: {},
        )
        d = _observation(self.b)
        boot = d["server_boot_id"]
        sent: list[dict] = []

        def fake_native(method, params=None, **kw):
            self.assertEqual(method, "execute_manipulation")
            sent.append(params)
            kw["on_accepted"]({"action_id": "42"})
            res = self._result()
            res["action_id"] = "42"
            return {"data": {"action_id": "42", "server_boot_id": boot, "result": res}}

        body = {k: np.asarray(v) for k, v in _actions(self.p, d["robot_info"], rows=3).items()}
        with patch.object(self.b, "call_native", side_effect=fake_native), _http_server(self.b, True) as url:
            client = DualRobotClient(url)
            try:
                self.assertEqual(client.control_state(), "started")
                self.assertEqual(client.dispatch(body, stop_event=threading.Event()), (3, True))
            finally:
                client.close()

        self.assertEqual(len(sent), 1)
        params_schema = load_ksystem_schema()["methods"]["execute_manipulation"]["params"]
        jsonschema.validate(sent[0], params_schema)

    def test_planning_rejection_and_force_stop_settled_receipts(self) -> None:
        self.b.controls = SimpleNamespace(
            action=SimpleNamespace(healthy=True),
            stop=SimpleNamespace(healthy=True),
            diagnostics=lambda: {},
        )
        boot = _observation(self.b)["server_boot_id"]

        def reject(method, params, **kw):
            kw["on_accepted"]({"action_id": "214"})
            result = {
                "action_id": "214",
                "status": 1,
                "code": "target_unreachable",
                "stage": "terminal_validation",
                "terminal_reason": "failed",
                "resources": [],
                "execution_ids": [],
                "execution_lineage_truncated": False,
            }
            return {"data": {"result": result, "server_boot_id": boot, "action_id": "214"}}

        with patch.object(self.b, "call_native", side_effect=reject):
            receipt = self.b.execute({"boot": boot, "epoch": 0, "params": {}, "rows": 16})
        self.assertEqual(receipt, {"status": "interrupted", "executed_steps": 0, "reason": "target_unreachable"})

        def force_settled(method, params, **kw):
            kw["on_accepted"]({"action_id": "25"})
            result = self._result()
            result.update(action_id="25", stage="completed", completion_policy="force_stop_settled")
            result["resources"][1].update(
                stopped_by_force=True,
                target_reached=False,
                terminal_reason="force_threshold_reached",
            )
            return {"data": {"result": result, "server_boot_id": boot, "action_id": "25"}}

        with patch.object(self.b, "call_native", side_effect=force_settled):
            f_receipt = self.b.execute({"boot": boot, "epoch": 0, "params": {}, "rows": 16})
        self.assertEqual(f_receipt["status"], "interrupted")
        self.assertEqual(f_receipt["completion_policy"], "force_stop_settled")
        self.assertIn("force_threshold_reached", f_receipt["error"])


class SingleArmPluginTests(unittest.TestCase):
    def test_dynamic_connection_id_from_profile_and_live_disabled_by_default(self) -> None:
        p_106 = load_profile("x1_106_v2")
        p_311 = load_profile("x1_311_v3")
        arm_106 = single.RightArmConfig(source_config="x1_106_v2")
        arm_311 = single.RightArmConfig(source_config="x1_311_v3")
        grip_311 = single.RightGripperConfig(source_config="x1_311_v3")
        cam_311 = single.RightCameraConfig(source_config="x1_311_v3")

        self.assertEqual(arm_106.connection_id, f"{p_106.machine_id}/right/{p_106.arms['right'].flange_frame}")
        self.assertEqual(arm_311.connection_id, f"{p_311.machine_id}/right/{p_311.arms['right'].flange_frame}")
        self.assertEqual(grip_311.connection_id, f"{p_311.machine_id}/right/gripper")
        self.assertTrue(cam_311.connection_id.startswith(f"{p_311.machine_id}/handcam/"))
        self.assertNotEqual(arm_106.connection_id, arm_311.connection_id)

        with patch.object(single, "hub", return_value=object()):
            arm = single.RightArm(arm_106, None)
        self.assertFalse(arm.live)
        with self.assertRaises(RuntimeError):
            arm.connect()


class ConsoleAndRecordingTests(unittest.TestCase):
    def test_yam_center_crop_and_skip_vs_force_contact_loop(self) -> None:
        client_policy = X1PolicyClient("https://api.pokebot.com/v1", robot="yam", image_height=None)
        source = np.random.default_rng(7).integers(256, size=(3, 360, 640, 3), dtype=np.uint8)
        pose = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        with patch.object(OpenAIChatPolicyClientBase, "infer_dual") as infer:
            infer.return_value.warnings = ()
            client_policy.infer_dual(
                head=source[0],
                left_wrist=source[1],
                right_wrist=source[2],
                left_pose7=pose,
                right_pose7=pose,
                left_gripper=1.0,
                right_gripper=0.0,
                instruction="test",
            )
        kwargs = infer.call_args.kwargs.copy()
        imgs = tuple(kwargs.pop(n) for n in ("head", "left_wrist", "right_wrist"))
        encoded = encode_dual_observation(images=imgs, image_height=None, **kwargs)
        self.assertEqual(len(encoded["content"]), 4)

        with tempfile.TemporaryDirectory() as td:
            replies = [
                {"status": "interrupted", "executed_steps": 0, "reason": "target_unreachable"},
                {
                    "status": "interrupted",
                    "completion_policy": "force_stop_settled",
                    "error": "left_arm / force_threshold_reached",
                },
                {"status": "completed", "executed_steps": 2},
            ]
            sent_idx = [0]

            def handle(req: httpx.Request) -> httpx.Response:
                if req.url.path == "/v1/info":
                    return httpx.Response(200, json={"control_state": "started"})
                if req.url.path == "/v1/stop":
                    return httpx.Response(200, json={"status": "stopped"})
                idx = sent_idx[0]
                sent_idx[0] += 1
                if sent_idx[0] == len(replies):
                    runloop._abort.set()
                return httpx.Response(200, json=replies[idx])

            dev = DualRobotClient("http://127.0.0.1:1")
            dev.close()
            dev._http = httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(handle))
            try:
                runloop = X1DualRun(
                    dev,
                    Mock(),
                    model="mock",
                    robot="yam",
                    url="",
                    token_configured=False,
                    data_dir=Path(td),
                    calibration=Mock(profile=Path(td) / "profile.json"),
                )
                runloop.tasks.begin("test")
                runloop.chunk_range = (0, 2)
                runloop.policy = Mock()
                rounds = [0]

                def obs():
                    rounds[0] += 1
                    return np.zeros(20), np.array([[rounds[0], 0, 0, 1, 0, 0, 0]] * 2, dtype=float), (None,) * 3

                runloop._observation = Mock(side_effect=obs)  # type: ignore[attr-defined]
                runloop.policy.infer_dual.side_effect = lambda **kw: DualActionChunk(
                    np.stack([kw["left_pose7"]] * 2),
                    np.ones(2),
                    np.stack([kw["right_pose7"]] * 2),
                    np.ones(2),
                    30,
                    1,
                    "test",
                    request_id=f"req-{rounds[0]}",
                )
                runloop._run(np.stack([np.eye(3)] * 2))
                self.assertEqual(runloop._skipped, 1)
                self.assertEqual(runloop._contacts, 1)
                self.assertEqual(runloop._executed_steps, 2)
            finally:
                dev.close()

    def test_multiview_task_recorder_encodes_h264(self) -> None:
        class _Cam:
            def read(self):
                return np.zeros((360, 640, 3), dtype=np.uint8), 0.0

        def _jpeg(color: str) -> str:
            buf = io.BytesIO()
            Image.new("RGB", (640, 360), color).save(buf, format="JPEG")
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            archive = TaskArchive(root / "tasks")
            arm = {"qpos": [1, 2, 3, 4, 5, 6, 7], "ee_extforce": [4, 5, 6], "gripper_angle": 52, "grasped": True}
            state = {"robot_info": {"arms": [arm, arm], "sensor_sequence": 1, "sensor_stale": False}}
            views = {
                k: ({"image": _jpeg(c), "capture_seq": i}, time.monotonic())
                for i, (k, c) in enumerate(zip(["ego", "left", "right"], ["red", "lime", "blue"]))
            }
            backend = SimpleNamespace(
                log_dir=root,
                lock=threading.RLock(),
                active=SimpleNamespace(accepted="9"),
                state=(state, time.monotonic()),
                images=views,
            )
            rec = TaskRecorder(backend, archive.root, root / "recordings")
            rec.start()
            try:
                task = archive.begin("fixture", camera=_Cam())
                deadline = time.monotonic() + 5.0
                while rec.status.get("frames", 0) < 3 and time.monotonic() < deadline:
                    time.sleep(0.02)
                archive.finish("stopped")
                while rec.status["state"] != "idle" and time.monotonic() < deadline:
                    time.sleep(0.02)
            finally:
                rec.close()
                archive.close()

            run_dir = rec.root / task["id"] / "run-0001"
            meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "ready", meta)
            self.assertTrue((run_dir / "combined.mp4").is_file())
            rows = list(csv.DictReader((run_dir / "telemetry.csv").read_text(encoding="utf-8").splitlines()))
            self.assertEqual(len(rows), meta["frames"])
            self.assertTrue(Path(_resolve_ffmpeg_exe()).exists())


if __name__ == "__main__":
    unittest.main()
