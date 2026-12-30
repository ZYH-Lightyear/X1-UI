"""Unit tests for ``methods.pear`` (CLI, planning, VLM request formatting, remote health, 3D projection)."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from methods.pear import cli as pear_cli
from methods.pear import pixel_to_3d as pear_p3d
from methods.pear import remote_capture as pear_remote
from x1_core.profile import load_ksystem_schema, load_profile
from x1_core.protocol import wire
from x1_core.protocol.native import Native


def _zero_action() -> dict[str, dict[str, int]]:
    return {
        p: dict.fromkeys(pear_cli.ARM_KEYS if p.endswith("_arm") else ("width",), 0)
        for p in pear_cli.PARTS
    }


class PearTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = pear_cli.load_config(pear_cli.HERE / "config.example.json")
        self.obs = {
            "server_boot_id": "boot",
            "robot_info": {
                "arms": [
                    {"ee_xquat_in_base": [0.3, 0.2, 1.0, 0.0, 0.0, 0.0, 1.0]},
                    {"ee_xquat_in_base": [0.3, -0.2, 1.0, 0.0, 0.0, 0.0, 1.0]},
                ]
            },
        }

    def test_no_change_generates_no_command(self) -> None:
        self.assertEqual(pear_cli.plan(_zero_action(), self.obs, self.cfg)["commands"], [])

    def test_cm_and_base_frame(self) -> None:
        a = _zero_action()
        a["left_arm"]["z"] = 2
        p = pear_cli.plan(a, self.obs, self.cfg)["commands"][0]["XquatMoveReq"]
        self.assertEqual(p["target_xyz"], [0.3, 0.2, 1.02])
        self.assertEqual(p["ik_domain"], "auto")
        self.assertEqual(p["position_frame"], "base_link")
        self.assertEqual(p["execution_policy"], "enqueue")

    def test_dual_is_atomic(self) -> None:
        a = _zero_action()
        a["left_arm"]["x"] = 1
        a["right_arm"]["y"] = 1
        cmds = pear_cli.plan(a, self.obs, self.cfg)["commands"]
        self.assertEqual(len(cmds), 1)
        self.assertIn("DualXquatMoveReq", cmds[0])

    def test_rpy_roundtrip(self) -> None:
        for angles in ([0.4, 0.5, -0.3], [-1.0, 0.6, 2.0]):
            self.assertTrue(
                all(abs(a - b) < 1e-9 for a, b in zip(angles, pear_cli.rpy(pear_cli.quat(angles))))
            )

    def test_bounds(self) -> None:
        a = _zero_action()
        a["left_arm"]["x"] = 4
        a["left_arm"]["y"] = 4
        with self.assertRaises(ValueError):
            pear_cli.plan(a, self.obs, self.cfg)
        a = _zero_action()
        a["left_arm"]["z"] = 1
        self.cfg["workspace_base_m"] = [[0.0, 0.5], [-0.5, 0.5], [0.0, 0.9]]
        with self.assertRaises(ValueError):
            pear_cli.plan(a, self.obs, self.cfg)

    def test_gripper_missing_calibration_rejects_whole_plan(self) -> None:
        a = _zero_action()
        a["left_arm"]["z"] = 1
        a["right_gripper"]["width"] = -1
        with self.assertRaises(ValueError):
            pear_cli.plan(a, self.obs, self.cfg)

    def test_gripper_order_and_sign(self) -> None:
        self.cfg["grippers"]["0"] = {"open_native": 80, "close_native": 2, "max_current": 0.5}
        a = _zero_action()
        a["left_arm"]["z"] = 1
        a["left_gripper"]["width"] = -100
        cmds = pear_cli.plan(a, self.obs, self.cfg)["commands"]
        self.assertIn("XquatMoveReq", cmds[0])
        self.assertEqual(cmds[1]["SetGripperReq"]["angle"], 2.0)

    def test_bad_outputs(self) -> None:
        for bad in (float("nan"), float("inf"), True, "1"):
            a = _zero_action()
            a["left_arm"]["x"] = bad  # type: ignore[assignment]
            with self.assertRaises(ValueError):
                pear_cli.validate_action(a)
        with self.assertRaises(ValueError):
            pear_cli.parse_action('{"x":1,"x":2}')
        with self.assertRaises(ValueError):
            pear_cli.parse_action("```json\n" + json.dumps(_zero_action()) + "\n``` extra")
        self.assertEqual(
            pear_cli.parse_action("```json\n" + json.dumps(_zero_action()) + "\n```"),
            _zero_action(),
        )

    def test_messagepack_binary_and_nonfinite(self) -> None:
        v = {
            "data": b"\x00\x01",
            "request_seq": "18446744073709551615",
            "a": [None, True, -1, 0.1],
        }
        self.assertEqual(wire.mp_unpack(wire.mp_pack(v)), v)
        with self.assertRaises(ValueError):
            wire.mp_pack(float("nan"))

    def _fake_native(self, frames: list[dict]) -> Native:
        class FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self._buffer = b"ready"
                self.sock = None

            def send_binary(self, b: bytes) -> None:
                self.sent.append(wire.mp_unpack(b))

            def recv(self) -> bytes:
                if not frames:
                    self._buffer = b""
                    raise TimeoutError("no more frames")
                data = wire.mp_pack(frames.pop(0))
                if not frames:
                    self._buffer = b""
                return data

        n = object.__new__(Native)
        n.boot = "boot"
        n.seq = 0
        n.max_message_bytes = wire.MAX_MESSAGE_BYTES
        n.w = FakeWS()  # type: ignore[assignment]
        return n

    def test_command_acceptance_is_not_completion(self) -> None:
        frames = [
            {"type": "accepted", "server_boot_id": "boot", "request_seq": "1", "action_id": "12"},
            {
                "type": "result",
                "server_boot_id": "boot",
                "request_seq": "1",
                "action_id": "12",
                "result": {"status": 0},
            },
        ]
        n = self._fake_native(frames)
        r = n.request("execute_manipulation", {}, write=True)
        self.assertEqual(r["result"]["status"], 0)
        self.assertEqual(len(frames), 0)

    def test_uncorrelated_and_restart_never_replay(self) -> None:
        for frames in (
            [{"type": "response", "server_boot_id": "other", "request_seq": "1", "result": {}}],
            [
                {
                    "type": "result",
                    "server_boot_id": "boot",
                    "request_seq": "1",
                    "action_id": "9",
                    "result": {"status": 0},
                }
            ],
        ):
            n = self._fake_native(list(frames))
            with self.assertRaises(RuntimeError):
                n.request("execute_manipulation", {}, write=True)
            self.assertEqual(len([x for x in n.w.sent if x["type"] == "call"]), 1)  # type: ignore[attr-defined]

    def test_health_requires_motor_validity(self) -> None:
        obs = {
            "status": {"controller_available": True, "actions": []},
            "robot_info": {
                "sensor_stale": False,
                "controller_running": False,
                "stability_status": "stable",
                "motor_angles_valid": [],
            },
        }
        with self.assertRaises(RuntimeError):
            pear_remote.healthy(obs)

    def test_request_schema(self) -> None:
        schema = load_ksystem_schema()
        defs = schema["methods"]["execute_manipulation"]["params"]["$defs"]
        for both in (False, True):
            a = _zero_action()
            a["left_arm"]["z"] = 1
            if both:
                a["right_arm"]["z"] = 1
            command = pear_cli.plan(a, self.obs, self.cfg)["commands"][0]
            name = next(iter(command))
            definition = defs["manipulation__wire_detail__" + name + "Fields"]
            self.assertTrue(set(definition["required"]) <= set(command[name]))

    def test_openai_image_request_and_result(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            obs = copy.deepcopy(self.obs)
            obs["capture_window_s"] = 1
            for arm in obs["robot_info"]["arms"]:
                arm["gripper_angle"] = 1
            pear_cli.dump(folder / "observation.json", obs)
            for side in ("head", "left", "right"):
                (folder / side).mkdir()
                (folder / side / "rgb.jpg").write_bytes(b"JPEG-fixture")
            reply = {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": json.dumps(_zero_action())}],
                    }
                ],
                "usage": {"total_tokens": 1},
            }

            def fake(req, timeout):
                body = json.loads(req.data)
                self.assertEqual(body["model"], "gpt-6-astra")
                self.assertEqual(
                    len([c for c in body["input"][0]["content"] if c["type"] == "input_image"]),
                    3,
                )
                self.assertFalse(body["store"])
                self.assertNotIn("token", body)
                return io.BytesIO(json.dumps(reply).encode("utf-8"))

            with (
                patch.dict(
                    pear_cli.os.environ,
                    {"OPENAI_API_KEY": "fake-test-key", "OPENAI_MODEL": "gpt-6-astra"},
                ),
                patch.object(pear_cli.urllib.request, "urlopen", fake),
            ):
                self.assertEqual(pear_cli.model_proposal(folder, "test", "openai", "xhigh"), _zero_action())
                self.assertTrue((folder / "action.json").exists())
                reply["status"] = "incomplete"
                with self.assertRaises(RuntimeError):
                    pear_cli.model_proposal(folder, "test", "openai", "xhigh")

    def test_pear_image_request(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            obs = copy.deepcopy(self.obs)
            obs["capture_window_s"] = 1
            for arm in obs["robot_info"]["arms"]:
                arm["gripper_angle"] = 1
            pear_cli.dump(folder / "observation.json", obs)
            for side in ("head", "left", "right"):
                (folder / side).mkdir()
                (folder / side / "rgb.jpg").write_bytes(b"JPEG-fixture")

            def fake(req, timeout):
                body = json.loads(req.data)
                self.assertEqual(body["model"], "qwen3_8_27b")
                self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])
                return io.BytesIO(
                    json.dumps(
                        {
                            "choices": [
                                {
                                    "finish_reason": "stop",
                                    "message": {"content": json.dumps(_zero_action())},
                                }
                            ]
                        }
                    ).encode("utf-8")
                )

            with (
                patch.dict(
                    pear_cli.os.environ,
                    {"PEAR_BASE_URL": "http://localhost:8000/v1", "PEAR_MODEL": "qwen3_8_27b"},
                ),
                patch.object(pear_cli.urllib.request, "urlopen", fake),
            ):
                self.assertEqual(pear_cli.model_proposal(folder, "test", "pear", "xhigh"), _zero_action())

    def test_remote_uses_profile_ssh_and_controller_without_hardcoding(self) -> None:
        prof = load_profile("x1_106_v2")
        with patch.object(pear_cli.subprocess, "run") as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stdout = json.dumps({"server_boot_id": "b1"}).encode("utf-8")
            out = pear_cli.remote("status", profile=prof)
            self.assertEqual(out["server_boot_id"], "b1")
            argv = mock_run.call_args.args[0]
            self.assertIn(prof.ssh.host, argv)
            sent_payload = json.loads(mock_run.call_args.kwargs["input"].decode("utf-8"))
            self.assertEqual(sent_payload["token_path"], prof.controller.token_path)
            self.assertEqual(sent_payload["port"], prof.controller.manipulation_port)

    def test_pixel_to_3d_optical_and_base_projection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cam_dir = Path(td)
            depth = np.zeros((4, 6), dtype=np.float32)
            depth[2, 3] = 0.5
            np.save(cam_dir / "depth.npy", depth, allow_pickle=False)
            meta = {
                "intrinsics_depth": {"fx": 100.0, "fy": 100.0, "cx": 1.0, "cy": 1.0},
                "geometry": {
                    "valid": True,
                    "camera_to_base_rotation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    "camera_to_base_translation": [0.1, 0.2, 0.3],
                },
                "camera": {
                    "source_timestamp_ns": 500,
                    "calibration": {"head_angles": {"sample_timestamp_ns": 900}},
                },
                "depth": {"source_timestamp_ns": 500},
                "robot": {"valid": True, "stale": False, "sensor_stale": False, "source_timestamp_ns": 900},
            }
            (cam_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            opt = pear_p3d.project(cam_dir, 3, 2, base=False)
            np.testing.assert_allclose(opt["camera_optical_xyz_m"], [0.01, 0.005, 0.5])
            base = pear_p3d.project(cam_dir, 3, 2, base=True)
            np.testing.assert_allclose(base["base_link_xyz_m"], [0.11, 0.205, 0.8])
            with self.assertRaises(ValueError):
                pear_p3d.project(cam_dir, 0, 0, base=False)

    def test_v3_profile_head_rgbd_capture_fallback_without_app_port(self) -> None:
        from PIL import Image
        from x1_core.kinematics.transforms import KinematicChain, head_camera_in_base
        from x1_core.remote.ssh import HeadRGBDCapture
        import zipfile

        v3_prof = load_profile("x1_311_v3")
        self.assertIsNone(v3_prof.controller.app_port)

        fixture_path = (
            Path(__file__).resolve().parents[1] / "fixtures" / "robot_311_sample.json"
        )
        sample_info = json.loads(fixture_path.read_text(encoding="utf-8"))[0]["info"]
        sample_info["sensor_stale"] = False
        sample_info["sample_timestamp_ns"] = 777000111

        jpg_buf = io.BytesIO()
        Image.new("RGB", (640, 352), (90, 120, 150)).save(jpg_buf, format="JPEG")
        mm = np.full((352, 640), 800, dtype=np.uint16)
        depth_intr = v3_prof.load_depth_calibration()["intrinsics"]
        fake_cap = HeadRGBDCapture(
            jpeg_bytes=jpg_buf.getvalue(),
            depth_mm=mm,
            pair_timestamp_ns=777000222,
            pair_timestamp_mono_ns=777000000,
            sync_delta_ns=50_000,
            intrinsics=(
                depth_intr["fx"],
                depth_intr["fy"],
                depth_intr["cx"],
                depth_intr["cy"],
            ),
        )
        fake_status = {
            "server_boot_id": "boot-v3",
            "status": {"controller_available": True, "actions": []},
            "robot_info": sample_info,
            "robot_monotonic_ns": 777000333,
        }
        hands_zip = io.BytesIO()
        with zipfile.ZipFile(hands_zip, "w") as zf:
            zf.writestr("left/rgb.jpg", jpg_buf.getvalue())
            zf.writestr("right/rgb.jpg", jpg_buf.getvalue())

        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(pear_cli, "capture_head_rgbd", return_value=fake_cap),
        ):
            out_dir = Path(td) / "v3_cap"
            orig_remote = pear_cli.remote

            def fake_remote(op, payload=None, *, profile=None):
                if op == "status":
                    return fake_status
                if op == "hands":
                    return hands_zip.getvalue()
                return orig_remote(op, payload, profile=profile)

            with patch.object(pear_cli, "remote", side_effect=fake_remote):
                obs = pear_cli.capture(out_dir, profile=v3_prof)
            self.assertEqual(obs["server_boot_id"], "boot-v3")
            self.assertTrue((out_dir / "head" / "rgb.jpg").is_file())
            self.assertTrue((out_dir / "head" / "depth.npy").is_file())
            proj = pear_p3d.project(out_dir / "head", 320, 176, base=True)
            chain = KinematicChain.from_profile(v3_prof)
            T_base_cam = head_camera_in_base(
                sample_info["motor_angles_rad"],
                chain,
                v3_prof.load_camera_calibration()["extrinsics"]["head"],
            )
            opt_xyz = np.asarray(proj["camera_optical_xyz_m"], dtype=float)
            expected_base = T_base_cam[:3, :3] @ opt_xyz + T_base_cam[:3, 3]
            np.testing.assert_allclose(proj["base_link_xyz_m"], expected_base, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
