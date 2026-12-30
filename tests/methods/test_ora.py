"""Lean, high-signal unit tests for ``methods.ora`` in ``.venv`` (zero cross-method imports)."""

from __future__ import annotations

import asyncio
import ast
import base64
from concurrent.futures import ThreadPoolExecutor
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from typing import Any
import unittest

import jsonschema
import msgpack
import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation
import websockets

from x1_core.services import load_services_config

if not load_services_config().ora_source.exists():
    pytest.skip("Optional third_party/ora checkout not present", allow_module_level=True)

from methods.ora import _upstream as ora_upstream
from methods.ora import bridge as b
from methods.ora.feedback import recent
from methods.ora.operator_session import Client, X1Station
from methods.ora.recording import Recording, decode_event, sample
from x1_core.kinematics.grippers import GripperMapper
from x1_core.kinematics.transforms import FrameMapper, pose_to_matrix
from x1_core.profile import RobotProfile, load_ksystem_schema, load_profile
from x1_core.trajectory import DualTrajectoryPlanner, apply_lookahead_timing, compute_calibration_id

ora_upstream.ensure_ora_importable()
from ora.playground import station_server  # noqa: E402
from ora.robot.protocol import make_message, pack_message, unpack_message  # noqa: E402


FIXTURE_STATUS_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "robot_106_final_status.json"


def _synthetic_jpegs() -> list[bytes]:
    images: list[bytes] = []
    for color in ((28, 64, 112), (48, 128, 72), (132, 64, 48)):
        buf = io.BytesIO()
        Image.new("RGB", (640, 360), color).save(buf, format="JPEG", quality=85)
        images.append(buf.getvalue())
    return images


def _load_fixture_sample() -> tuple[dict[str, Any], list[bytes], dict[str, Any]]:
    snap = json.loads(FIXTURE_STATUS_PATH.read_text(encoding="utf-8"))
    info = copy.deepcopy(snap["robot_info"])
    info["sensor_stale"] = False
    raw = _synthetic_jpegs()
    meta = {
        "captures": {
            k: {"capture_seq": idx + 1, "source_age_s": 0.01}
            for idx, k in enumerate(b.KEYS)
        },
        "sensor_sequence": info["sensor_sequence"],
        "server_boot_id": snap["server_boot_id"],
        "hardware_synchronized": False,
    }
    return info, raw, meta


def fake_rows() -> np.ndarray:
    rows = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0] * 2, (5, 1)).astype(np.float32)
    rows[:, 0] = np.arange(1, 6) * 0.002
    rows[-1, 9] = 1
    return rows


class TestOraLayeringAndBridge(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.profile = load_profile("x1_106_v2")
        self.info, self.raw, self.meta = _load_fixture_sample()
        self.frames = json.loads(ora_upstream.resolve_ora_frames_path().read_text(encoding="utf-8"))
        self.anchor = b.Anchor(self.info, self.frames, profile=self.profile)
        self.params_schema = load_ksystem_schema()["methods"]["execute_manipulation"]["params"]

    def test_zero_roboapi_or_integration_imports_in_methods_ora(self) -> None:
        ora_dir = Path(b.__file__).resolve().parent
        for py_path in sorted(ora_dir.glob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith(("methods.roboapi", "integration")))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith(("methods.roboapi", "integration")))

    def test_upstream_loader_actionable_error_when_missing(self) -> None:
        with self.assertRaisesRegex(ImportError, "ORA_SOURCE"):
            ora_upstream.ensure_ora_importable(env={"ORA_SOURCE": "/nonexistent/ora/checkout"})

    def test_station_images_ego_crop_and_closure_encoding(self) -> None:
        imgs = b.station_images(self.raw)
        self.assertEqual([list(im.shape) for im in imgs], b.SHAPES)
        self.assertAlmostEqual(
            float(self.anchor.state[9]),
            1.0 - self.info["arms"][0]["gripper_angle"] / 100.0,
            places=6,
        )
        for j, arm in enumerate(self.info["arms"]):
            ee = pose_to_matrix(arm["ee_xquat_in_base"])[:3, :3]
            expected = self.anchor.world[:3, :3] @ ee
            np.testing.assert_allclose(
                self.anchor.state[10 * j + 3 : 10 * j + 9],
                np.r_[-expected[:, 1], expected[:, 0]],
                atol=1e-7,
            )

    def test_world_rotation_nonzero_tcp_and_ksystem_schema_parity(self) -> None:
        frames = copy.deepcopy(self.frames)
        frames["world_from_base"] = [
            0.3,
            0.2,
            0.0,
            *Rotation.from_euler("z", 90.0, degrees=True).as_quat(),
        ]
        frames["ee_from_grasp"]["left"][2] = 0.045
        anchor = b.Anchor(self.info, frames, profile=self.profile)
        rows = fake_rows()
        rot = Rotation.from_euler("x", 0.2).as_matrix()
        rows[:, 3:9] = rot[:, :2].T.flatten()
        out = anchor.preview(rows)
        jsonschema.validate(out["native_request"], self.params_schema)

        last = pose_to_matrix(out["arms"]["left"]["last_ee_base"])
        actual = anchor.world @ last @ anchor.tools[0]
        np.testing.assert_allclose(actual[:3, 3], anchor.poses[0][:3, 3] + [0.01, 0.0, 0.0], atol=1e-8)
        np.testing.assert_allclose(actual[:3, :3], rot @ anchor.poses[0][:3, :3], atol=1e-7)

        req = out["native_request"]["DualFollowXquatTrajectoryReq"]
        self.assertEqual(req["gpos_0"], [100.0, 100.0, 100.0, 100.0, 0.0])
        self.assertEqual(req["gpos_1"], [100.0] * 5)

    def test_invalid_rot6d_and_closure_rejected(self) -> None:
        bad = fake_rows()
        bad[0, 6:9] = bad[0, 3:6]
        with self.assertRaises(ValueError):
            self.anchor.preview(bad)

        bad_grip = fake_rows()
        bad_grip[0, 9] = 1.2
        with self.assertRaises(ValueError):
            self.anchor.preview(bad_grip)

    async def test_episode_v6_websocket_text_then_action_turn(self) -> None:
        seen_obs: list[dict[str, Any]] = []

        async def mock_ora_v6(ws: Any) -> None:
            hello = make_message(
                "server_hello",
                "conn-0",
                server_id="mock-ora",
                checkpoint_sha256="synthetic",
                config_sha256="synthetic",
                action_space_id=b.SPACE,
                state_dim=20,
                action_dim=20,
                camera_keys=b.CAMERAS,
                camera_shapes=b.SHAPES,
                action_horizon=5,
                replan_stride=5,
                action_start_offset_steps=5,
                max_context_tokens=65536,
                decode_options_override=True,
                max_image_tokens=None,
            )
            await ws.send(pack_message(hello))
            start_msg = unpack_message(await ws.recv())
            self.assertEqual(start_msg["type"], "start_episode")
            self.assertEqual(start_msg["robot_id"], self.profile.machine_id)
            sid = start_msg["session_id"]

            obs0 = unpack_message(await ws.recv())
            seen_obs.append(obs0)
            await ws.send(
                pack_message(
                    make_message("text_done", sid, observation_seq=0, turn_id=0, text="ready")
                )
            )

            obs1 = unpack_message(await ws.recv())
            seen_obs.append(obs1)
            await ws.send(
                pack_message(
                    make_message(
                        "action_chunk",
                        sid,
                        observation_seq=1,
                        turn_id=1,
                        action_space_id=b.SPACE,
                        capture_time_ns=obs1["capture_time_ns"],
                        actions=fake_rows(),
                        timing={"infer_ms": 12.0},
                    )
                )
            )
            close_msg = unpack_message(await ws.recv())
            self.assertEqual(close_msg["type"], "close_episode")

        async with websockets.serve(mock_ora_v6, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            resp, actions = await asyncio.wait_for(
                b.predict(
                    f"ws://127.0.0.1:{port}/",
                    "Pick up the blue cup.",
                    b.model_images(self.raw),
                    self.anchor.state,
                    profile=self.profile,
                ),
                5.0,
            )
        self.assertEqual(resp["observation_seq"], 1)
        self.assertEqual(len(seen_obs), 2)
        assert actions is not None
        np.testing.assert_allclose(actions, fake_rows(), atol=1e-6)


class TestOraStationFeedbackAndRecording(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.profile = load_profile("x1_106_v2")
        self.info, self.raw, self.meta = _load_fixture_sample()
        self.planner = DualTrajectoryPlanner(self.profile)
        self.frame_maps = {s: FrameMapper(self.profile.arms[s]) for s in ("left", "right")}
        self.grippers = {s: GripperMapper(self.profile.grippers[s]) for s in ("left", "right")}
        self.sent_requests: list[dict[str, Any]] = []
        self.next_receipt: dict[str, Any] = {"status": "completed", "executed_steps": 5}
        self.transient_409s: list[str] = []

        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _json(self, code: int, data: Any) -> None:
                raw = json.dumps(data).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if parent.transient_409s:
                    self._json(409, {"error": parent.transient_409s.pop(0)})
                    return
                eepose: list[float] = []
                for idx, side in enumerate(("left", "right")):
                    arm = parent.info["arms"][idx]
                    eepose.extend(parent.frame_maps[side].observe(arm["ee_xquat_in_base"]))
                    eepose.append(parent.grippers[side].observe(arm["gripper_angle"]))
                obs = {
                    "state_eepose": eepose,
                    "x1_metadata": parent.meta,
                    **{
                        "camera_" + k: "data:image/jpeg;base64," + base64.b64encode(img).decode("ascii")
                        for k, img in zip(b.KEYS, parent.raw)
                    },
                }
                if self.path == "/v1/ora/observation":
                    self._json(
                        200,
                        {
                            "observation": obs,
                            "robot_info": parent.info,
                            "machine_id": parent.profile.machine_id,
                            "calibration_id": compute_calibration_id(parent.profile),
                            "motion_enabled": True,
                        },
                    )
                elif self.path == "/v1/observation":
                    self._json(200, obs)
                elif self.path == "/v1/diagnostics":
                    self._json(200, {"robot_info": parent.info, "server_boot_id": "boot"})
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                speed = float(payload.pop("_ora_speed", 1.0))
                chunk = parent.planner.build_chunk(payload, parent.info)
                apply_lookahead_timing(chunk, parent.profile, speed)
                parent.sent_requests.append(chunk["native_request"])
                self._json(200, parent.next_receipt)

            def log_message(self, *args: Any) -> None:
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)
        self.station = X1Station(Client(self.http.server_port), profile=self.profile)

    def test_station_capture_transient_retry_speed_lookahead_and_zero_step_skip(self) -> None:
        self.transient_409s = ["Stale camera left (1.05s)", "Controller state is stale"]
        snap = self.station.capture()
        self.assertEqual(len(self.transient_409s), 0)
        self.assertEqual(snap["state"].shape, (20,))

        receipt = self.station.execute(fake_rows(), snap["state"], None, speed=0.5)
        self.assertEqual(receipt["status"], "completed")
        req = self.sent_requests[0]["DualFollowXquatTrajectoryReq"]
        self.assertAlmostEqual(req["segment_durations_s"][0], 5.0 / 15.0)
        self.assertAlmostEqual(req["linear_velocity_mps"], 0.01)

        # Zero-step target_unreachable is returned cleanly for re-observation
        snap2 = self.station.capture()
        self.next_receipt = {"status": "interrupted", "reason": "target_unreachable", "executed_steps": 0}
        r2 = self.station.execute(fake_rows(), snap2["state"], None, speed=1.0)
        self.assertEqual(r2["executed_steps"], 0)

        # Non-transient 409 fails immediately without retry loop
        self.transient_409s = ["Controller is not started"]
        with self.assertRaisesRegex(RuntimeError, "409: Controller is not started"):
            self.station.capture()

    def test_feedback_tail_parser(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "execution.jsonl"
            self.assertTrue(recent(log)["unavailable"])
            unreachable = {
                "status": 1,
                "code": "target_unreachable",
                "stage": "terminal_validation",
                "terminal_reason": "failed",
                "execution_lineage_truncated": False,
                "execution_ids": [],
                "resources": [],
                "error": "terminal rotation tolerance was not reached",
                "planning": {
                    "metrics": [
                        {"name": "terminal_rotation_error_rad", "value": 0.5},
                        {"name": "terminal_position_error_m", "value": 0.0131},
                    ]
                },
            }
            with log.open("w", encoding="utf-8") as f:
                f.write(json.dumps({"time_unix": 100, "result": {"action_id": "14", "result": unreachable}}) + "\n")
                f.write(
                    json.dumps(
                        {
                            "time_unix": 101,
                            "result": {"action_id": "15", "result": {"status": 0, "code": "none", "resources": []}},
                        }
                    )
                    + "\n"
                )
            events = recent(log)["events"]
            self.assertEqual([e["action"] for e in events], ["15", "14"])
            self.assertIn("姿态超差", events[1]["message"])
            self.assertIn("未执行", events[1]["message"])

    async def test_recording_5fps_mp4_export(self) -> None:
        obs = {
            "x1_metadata": self.meta,
            **{"camera_" + k: base64.b64encode(r).decode("ascii") for k, r in zip(b.KEYS, self.raw)},
        }
        fixture_src = lambda: sample(
            lambda route: {"observation": obs, "diagnostics": {"robot_info": self.info}}[route]
        )

        with tempfile.TemporaryDirectory() as folder:
            run = Recording("tab-1", prompt="Pick up the blue cup.", root=Path(folder), source=fixture_src)
            try:
                run.push({"type": "route", "route": "reasoning", "turn_id": 1})
                run.push({"type": "text_delta", "turn_id": 1, "text": "Analyzing scene"})
                run.push({"type": "action_chunk", "turn_id": 2, "actions": fake_rows().tolist()})
                reply = msgpack.packb(
                    {
                        "type": "reply",
                        "id": "pilot-1",
                        "exec_metrics": {"status": "interrupted", "reason": "target_unreachable", "executed_steps": 0},
                    }
                )
                evt = decode_event("station", reply)
                assert evt is not None
                run.push(evt)
                await asyncio.sleep(0.45)
            finally:
                run.stop()
                await asyncio.to_thread(run.thread.join, 8.0)

            self.assertEqual(run.state, "saved", run.error)
            frames = [
                json.loads(line)
                for line in (run.folder / "frames.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            assert run.end is not None
            self.assertEqual(len(frames), math.ceil(run.end * 5))
            probe = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=r_frame_rate,width,height",
                    "-of",
                    "json",
                    str(run.folder / "review.mp4"),
                ]
            )
            self.assertEqual(
                json.loads(probe)["streams"][0],
                {"width": 1920, "height": 1080, "r_frame_rate": "5/1"},
            )


if __name__ == "__main__":
    unittest.main()
