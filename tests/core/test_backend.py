"""Offline tests for ``x1_core.services``, ``x1_core.backend``, and ``scripts/x1ctl.py``."""

from __future__ import annotations

import ast
import base64
import importlib.util
import io
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation

from x1_core.backend import (
    MonitorClient,
    OperatorStop,
    X1RobotBackend,
    camera_name,
    decode_head_rgb,
    dispatch_step_rpc,
    export_letterbox_observation,
    observe_with_head_rgbd,
    read_arm_state,
)
from x1_core.kinematics.cameras import RegisteredHeadDepth
from x1_core.profile import load_profile
from x1_core.protocol.native import DispatchRejected
from x1_core.remote.ssh import HeadRGBDCapture
from x1_core.services import (
    activate_third_party_source,
    load_services_config,
    resolve_repo_root,
)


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


def _jpeg_bytes(color: tuple[int, int, int], size_wh: tuple[int, int] = (448, 252)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size_wh, color)
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _synthetic_sample() -> tuple[dict[str, Image.Image], dict[str, Any], dict[str, Any]]:
    preview_file = REPO_ROOT / "apps" / "control_hub" / "preview" / "samples.json"
    info = json.loads(preview_file.read_text(encoding="utf-8"))[0]["info"]
    images = {
        "head": Image.new("RGB", (448, 252), (180, 40, 40)),
        "left_wrist": Image.new("RGB", (448, 252), (40, 180, 40)),
        "right_wrist": Image.new("RGB", (448, 252), (40, 40, 180)),
    }
    obs = {
        "arms": {
            "left": {
                "base_T_ee_xyz_m_xyzw": list(info["arms"][0]["ee_xquat_in_base"]),
                "opening": info["arms"][0]["gripper_angle"] / 100.0,
                "grasped": False,
                "running": False,
            },
            "right": {
                "base_T_ee_xyz_m_xyzw": list(info["arms"][1]["ee_xquat_in_base"]),
                "opening": info["arms"][1]["gripper_angle"] / 100.0,
                "grasped": True,
                "running": False,
            },
        },
        "joints": list(info["motor_angles_rad"]),
        "sequence": "124396601",
        "age_s": 0.05,
        "image_age_s": {"head": None, "left_wrist": 0.1, "right_wrist": 0.12},
        "ready": True,
        "busy": False,
        "head_pair_timestamp_ns": 999888777,
    }
    mm = np.full((352, 640), 720, dtype=np.uint16)
    mm[0, 0] = 0
    depth_cal = load_profile("x1_311_v3").load_depth_calibration()["intrinsics"]
    packet = {
        "jpg": np.frombuffer(_jpeg_bytes((180, 40, 40), (1280, 720)), dtype=np.uint8),
        "mm": mm,
        "stamp": np.array(999888777, dtype=np.int64),
        "intrinsics": np.array(
            [depth_cal["fx"], depth_cal["fy"], depth_cal["cx"], depth_cal["cy"]],
            dtype=np.float64,
        ),
    }
    return images, obs, packet


def test_services_config_ports_urls_and_env_overrides(tmp_path: Path) -> None:
    cfg = load_services_config(env={})
    assert cfg.control_hub_port == 8787
    assert cfg.roboapi_client_port == 18766
    assert cfg.roboapi_console_port == 8080
    assert cfg.roboapi_policy_port == 8081
    assert cfg.ora_playground_port == 8770
    assert cfg.riemann_console_port == 8788
    assert cfg.sim_viewer_port == 8789
    assert cfg.policy_eval_port == 18797
    assert cfg.ora_sglang_port == 18372
    assert cfg.riemann_vllm_port == 18380
    assert cfg.nativerua_vllm_port == 18381
    assert cfg.control_hub_url == "http://127.0.0.1:8787"
    assert cfg.ora_sglang_ws_url == "ws://127.0.0.1:18372"
    assert cfg.riemann_vllm_api_base == "http://127.0.0.1:18380/v1"
    assert cfg.nativerua_vllm_chat_url == "http://127.0.0.1:18381/v1/chat/completions"

    tp = tmp_path / "custom_tp"
    dd = tmp_path / "custom_data"
    ora_src = tmp_path / "custom_ora"
    riemann_src = tmp_path / "custom_riemann"
    native_src = tmp_path / "custom_native"
    ksys_src = tmp_path / "custom_ksys"
    for p in (tp, dd, ora_src, riemann_src, native_src, ksys_src):
        p.mkdir()

    overridden = load_services_config(
        env={
            "X1_H20_HOST": "custom_h20",
            "X1_THIRD_PARTY_DIR": str(tp),
            "X1_DATA_DIR": str(dd),
            "X1_CONTROL_HUB_URL": "http://127.0.0.1:19999/",
            "ORA_SOURCE": str(ora_src),
            "RIEMANN_SOURCE": str(riemann_src),
            "NATIVERUA_SOURCE": str(native_src),
            "KSYSTEM_HOST_SOURCE": str(ksys_src),
        }
    )
    assert overridden.h20_ssh_host == "custom_h20"
    assert overridden.third_party_dir == tp.resolve()
    assert overridden.data_dir == dd.resolve()
    assert overridden.control_hub_url == "http://127.0.0.1:19999"
    assert overridden.ora_source == ora_src.resolve()
    assert overridden.riemann_source == riemann_src.resolve()
    assert overridden.nativerua_source == native_src.resolve()
    assert overridden.ksystem_host_source == ksys_src.resolve()

    activated = activate_third_party_source("ora", services=overridden)
    assert activated == ora_src.resolve()


def test_monitor_client_and_observe_with_head_rgbd() -> None:
    profile = load_profile("x1_311_v3")
    _, sample_obs, sample_pkt = _synthetic_sample()
    b64_frame = "data:image/jpeg;base64," + base64.b64encode(
        _jpeg_bytes((20, 40, 60), (448, 252))
    ).decode("ascii")

    monitor_payload = {
        "sequence": sample_obs["sequence"],
        "joints": sample_obs["joints"],
        "age": 0.08,
        "ready": True,
        "busy": False,
        "arms": [
            {
                "pose": sample_obs["arms"]["left"]["base_T_ee_xyz_m_xyzw"],
                "jaw": 75.0,
                "grasped": False,
                "running": False,
            },
            {
                "pose": sample_obs["arms"]["right"]["base_T_ee_xyz_m_xyzw"],
                "jaw": 25.0,
                "grasped": True,
                "running": False,
            },
        ],
        "frames": {"ego": b64_frame, "left": b64_frame, "right": b64_frame},
        "ages": {"ego": 0.11, "left": 0.15, "right": 0.16},
    }

    seen_urls: list[str] = []

    def fake_opener(url: str, timeout: float) -> dict[str, Any]:
        seen_urls.append(url)
        assert timeout == 4.0
        return monitor_payload

    client = MonitorClient("http://127.0.0.1:8787", opener=fake_opener)
    rgb_only, info_rgb = client.observe(profile=profile)
    assert seen_urls == ["http://127.0.0.1:8787/monitor"]
    assert set(rgb_only) == {"head", "left_wrist", "right_wrist"}
    assert info_rgb["arms"]["left"]["opening"] == pytest.approx(0.75)
    assert info_rgb["arms"]["right"]["opening"] == pytest.approx(0.25)
    assert info_rgb["image_age_s"]["head"] == pytest.approx(0.11)

    cap = HeadRGBDCapture(
        jpeg_bytes=sample_pkt["jpg"].tobytes(),
        depth_mm=sample_pkt["mm"],
        pair_timestamp_ns=123456789,
        pair_timestamp_mono_ns=123456000,
        sync_delta_ns=100,
        intrinsics=tuple(float(x) for x in sample_pkt["intrinsics"].tolist()),  # type: ignore[arg-type]
    )
    rgbd_imgs, rgbd_info, rgbd_pkt = observe_with_head_rgbd(
        profile, client, capture_fn=lambda _: cap
    )
    assert rgbd_imgs["head"].size == (448, 252)
    assert rgbd_info["image_age_s"]["head"] is None
    assert rgbd_info["head_pair_timestamp_ns"] == 123456789
    assert rgbd_info["depth_source"] == "head"
    assert rgbd_info["depth_size_wh"] == [640, 352]
    assert np.array_equal(rgbd_pkt["mm"], sample_pkt["mm"])
    assert decode_head_rgb(rgbd_pkt).size == (448, 252)


def test_robot_backend_perception_kinematics_and_letterbox_parity(tmp_path: Path) -> None:
    profile = load_profile("x1_311_v3")
    sample = _synthetic_sample()

    with pytest.raises(ValueError, match="Replay is read-only"):
        X1RobotBackend(profile, live=True, sample=sample)

    robot = X1RobotBackend(profile, live=False, sample=sample)
    assert robot.control_pair is None
    assert camera_name("left") == "left_wrist"
    assert camera_name("head") == "head"

    # Exact parity against reference world_from_base @ base_T_ee @ ee_grasp Euler ZYX formula
    w_T_b = profile.table.world_from_base()
    ee_grasp = profile.arms["left"].ee_to_grasp.as_matrix()  # type: ignore[union-attr]
    pose7 = sample[1]["arms"]["left"]["base_T_ee_xyz_m_xyzw"]
    T_pose = np.eye(4)
    T_pose[:3, :3] = Rotation.from_quat(pose7[3:]).as_matrix()
    T_pose[:3, 3] = pose7[:3]
    T_ref = w_T_b @ T_pose @ ee_grasp
    heading, pitch, roll = Rotation.from_matrix(T_ref[:3, :3]).as_euler("ZYX", degrees=True)
    ref_angles = (float(pitch), float((heading + 90.0) % 360.0 - 180.0), float(roll))
    left_state = robot.state().left
    np.testing.assert_allclose(left_state.at, T_ref[:3, 3], atol=1e-12)
    np.testing.assert_allclose(left_state.angles, ref_angles, atol=1e-12)

    # Depth, plane, and stereo triangulation in to_world()
    depth_spot = robot.to_world("head", (220, 120))
    assert len(depth_spot.xyz) == 3
    with pytest.raises(ValueError, match="No depth at this pixel"):
        robot.to_world("head", (0, 0))
    with pytest.raises(ValueError, match="Wrist views are RGB only"):
        robot.to_world("left_wrist", (100, 100))

    plane_spot = robot.to_world("head", (220, 120), z=0.76)
    assert plane_spot.xyz[2] == pytest.approx(0.76, abs=1e-9)

    uv_head = robot.camera("head").project(depth_spot.xyz)
    uv_left = robot.camera("left_wrist").project(depth_spot.xyz)
    assert uv_head is not None and uv_left is not None
    stereo_spot = robot.to_world("head", uv_head, pair=("left_wrist", uv_left))
    np.testing.assert_allclose(stereo_spot.xyz, depth_spot.xyz, atol=1e-6)
    assert stereo_spot.gap_mm is not None and stereo_spot.gap_mm < 1e-3

    # look() grid / marks / tile / crop / zoom
    tiled = robot.look("all", tile=True, grid=True, marks=[("world", depth_spot.xyz, "pt")])
    assert isinstance(tiled, Image.Image)
    assert tiled.size == (448 * 3, 252)
    cropped = robot.look("head", crop=(10, 10, 90, 70), zoom=2)
    assert isinstance(cropped, Image.Image)
    assert cropped.size == (160, 120)

    # Preview goto, gripper, and home without controller connection
    goto_preview = robot.goto("left", by=(0.0, 0.0, 0.02), grip="open", dry_run=True)
    assert goto_preview.executed is False
    assert goto_preview.request["XquatMoveReq"]["arm_id"] == 0
    assert goto_preview.request["XquatMoveReq"]["gpos"] == [100.0]
    assert goto_preview.request["XquatMoveReq"]["linear_velocity_mps"] == pytest.approx(0.25)

    grip_preview = robot.gripper("right", "close")
    assert grip_preview.executed is False
    assert grip_preview.request["SetGripperReq"] == {
        "arm_id": 1,
        "angle": 0.0,
        "delta_angle": None,
        "max_current": None,
        "timeout": 3.0,
        "check": True,
    }
    home_preview = robot.home("both", dry_run=True)
    assert set(home_preview) == {"left", "right"}

    # Letterbox observation export & RegisteredHeadDepth round-trip unmapping
    export_dir = tmp_path / "rgb"
    exported = export_letterbox_observation(export_dir, "Stack blocks", robot)
    assert exported["machine_id"] == profile.machine_id
    assert exported["head_depth"]["rect"] == [0, 60, 640, 360]
    assert (export_dir / "head_mm.npy").is_file()
    with Image.open(export_dir / "head.png") as head_lb:
        assert head_lb.size == (640, 480)

    head_cam_lb = robot.camera("head")
    from x1_core.kinematics.cameras import CameraModel

    lb_cam = CameraModel(
        K=np.asarray(exported["cameras"]["head"]["K"]),
        world_T_camera=np.asarray(exported["cameras"]["head"]["T"]),
        size=(640, 480),
    )
    reg_depth = RegisteredHeadDepth(
        lb_cam,
        np.load(export_dir / "head_mm.npy", allow_pickle=False),
        exported["head_depth"]["rect"],
    )
    # Padding pixel y=10 lies outside rect=[0, 60, 640, 360] -> None
    assert reg_depth.spot((320, 10)) is None
    # Center pixel (320, 240) maps to valid 0.720 m optical depth
    center_spot = reg_depth.spot((320, 240))
    assert center_spot is not None
    _ = head_cam_lb


def test_robot_backend_live_dispatch_and_emergency_cancel() -> None:
    profile = load_profile("x1_311_v3")
    images, obs, pkt = _synthetic_sample()
    preview_info = json.loads(
        (REPO_ROOT / "apps" / "control_hub" / "preview" / "samples.json").read_text(
            encoding="utf-8"
        )
    )[0]["info"]

    calls: list[tuple[str, Any]] = []
    cancels: list[dict[str, Any]] = []
    mode = {"behavior": "ok"}

    class FakeNativeClient:
        def request(self, method: str, params: Any = None, **kw: Any) -> Any:
            calls.append((method, params))
            if method == "get_status":
                if mode["behavior"] == "hold":
                    return {"hold_requested": True, "cancel_requested": False}
                return {"hold_requested": False, "cancel_requested": False}
            if method == "get_robot_info":
                return preview_info
            if method == "execute_manipulation":
                if mode["behavior"] == "reject":
                    raise DispatchRejected("planner busy")
                if mode["behavior"] == "drop":
                    raise ConnectionError("socket lost mid-flight")
                return {
                    "action_id": "77",
                    "server_boot_id": "boot-1",
                    "result": {
                        "status": 0,
                        "stage": "completed",
                        "execution_ids": ["exec-1"],
                        "resources": [{"resource": "left_arm", "status": 0, "target_reached": True}],
                    },
                }
            raise AssertionError(method)

    fake_pair = SimpleNamespace(
        boot="boot-1",
        stop=SimpleNamespace(healthy=True),
        action=SimpleNamespace(lock=threading.Lock(), client=FakeNativeClient()),
        cancel=lambda **kw: cancels.append(kw),
        close=lambda: calls.append(("close", None)),
    )

    monitor = MonitorClient(
        "http://127.0.0.1:8787",
        opener=lambda _u, _t: {
            "sequence": obs["sequence"],
            "joints": obs["joints"],
            "age": 0.05,
            "ready": True,
            "busy": False,
            "arms": [
                {"pose": obs["arms"]["left"]["base_T_ee_xyz_m_xyzw"], "jaw": 50.0, "grasped": False, "running": False},
                {"pose": obs["arms"]["right"]["base_T_ee_xyz_m_xyzw"], "jaw": 50.0, "grasped": False, "running": False},
            ],
            "frames": {
                k: "data:image/jpeg;base64," + base64.b64encode(_jpeg_bytes((10, 20, 30))).decode("ascii")
                for k in ("ego", "left", "right")
            },
            "ages": {"ego": 0.1, "left": 0.1, "right": 0.1},
        },
    )

    with X1RobotBackend(
        profile,
        live=True,
        monitor_client=monitor,
        control_pair_factory=lambda _p: fake_pair,  # type: ignore[arg-type]
        rgbd_capture_fn=lambda _p: pkt,
        cancel_reason="unit_test_stop",
    ) as backend:
        backend.sync_state()
        res = backend.goto("left", by=(0.0, 0.0, 0.01))
        assert res.ok is True
        assert res.executed is True
        assert res.reached is True

        mode["behavior"] = "reject"
        rej = backend.goto("left", by=(0.0, 0.0, 0.01))
        assert rej.executed is False
        assert rej.ok is False
        assert rej.rejected == "planner busy"

        mode["behavior"] = "drop"
        with pytest.raises(ConnectionError):
            backend.goto("right", by=(0.0, 0.0, 0.01))
        assert cancels == [{"reason": "unit_test_stop", "arm_id": 1, "timeout": 3.0}]

        mode["behavior"] = "hold"
        with pytest.raises(OperatorStop):
            backend.sync_state()

    assert ("close", None) in calls
    assert read_arm_state(
        obs["arms"]["left"]["base_T_ee_xyz_m_xyzw"], 0.5, False, profile=profile
    ).opening == pytest.approx(0.5)


def test_dispatch_step_rpc_and_operator_stop() -> None:
    events: list[dict[str, Any]] = []

    class DummyRobot:
        def goto(self, arm: str, xyz: Any, **kw: Any) -> Any:
            return SimpleNamespace(
                ok=True,
                reached=True,
                executed=True,
                receipt={"result": {"status": 0, "stage": "completed", "resources": []}},
            )

        def gripper(self, arm: str, opening: Any) -> Any:
            return SimpleNamespace(
                ok=False,
                reached=False,
                executed=True,
                receipt={
                    "result": {
                        "status": 2,
                        "stage": "execution",
                        "code": "cancelled",
                        "terminal_reason": "cancelled",
                        "resources": [],
                    }
                },
            )

    dummy = DummyRobot()
    assert dispatch_step_rpc(dummy, {"id": 1, "op": "observe"}, live=False) == {}
    with pytest.raises(RuntimeError, match="Read-only session"):
        dispatch_step_rpc(
            dummy,
            {"id": 1, "op": "goto", "arm": "left", "xyz": [0, 0, 0], "angles": [0, 0, 0]},
            live=False,
        )

    out = dispatch_step_rpc(
        dummy,
        {"id": 2, "op": "goto", "arm": "left", "xyz": [0.1, 0.2, 0.8], "angles": [90, 0, 0], "grip": 1.0},
        live=True,
        log=lambda **ev: events.append(ev),
    )
    assert out == {"ok": True, "reached": True, "executed": True}
    assert len(events) == 2

    with pytest.raises(OperatorStop):
        dispatch_step_rpc(
            dummy,
            {"id": 3, "op": "gripper", "arm": "left", "opening": 0.0},
            live=True,
        )


def test_x1ctl_diagnostics_cli(capsys: pytest.CaptureFixture[str]) -> None:
    spec = importlib.util.spec_from_file_location(
        "x1ctl_script", REPO_ROOT / "scripts" / "x1ctl.py"
    )
    assert spec is not None and spec.loader is not None
    x1ctl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(x1ctl)

    report = x1ctl.collect_full_report(
        probe_fn=lambda _host, port: port == 8787,
        run_ssh_check=False,
    )
    profile_ids = {p["profile_id"] for p in report["profiles"]}
    assert {"x1_106_v2", "x1_311_v3"} <= profile_ids
    svc_by_name = {s["service"]: s for s in report["services"]}
    assert svc_by_name["control_hub"]["listening"] is True
    assert svc_by_name["riemann_console"]["listening"] is False

    rc = x1ctl.main(["--json", "--no-ssh-check", "profiles"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert any(item["profile_id"] == "x1_311_v3" for item in parsed)


def test_backend_and_x1ctl_zero_hardcoding_and_layer_isolation() -> None:
    targets = [
        REPO_ROOT / "src" / "x1_core" / "services.py",
        *sorted((REPO_ROOT / "src" / "x1_core" / "backend").glob("*.py")),
        REPO_ROOT / "scripts" / "x1ctl.py",
    ]
    for path in targets:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in {"apps", "methods", "integration"}, f"{path}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in {"apps", "methods", "integration"}, f"{path}: {node.module}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for bad in _forbidden_literals():
                    assert bad not in node.value, f"Hardcoded {bad!r} in {path}:{node.lineno}"
