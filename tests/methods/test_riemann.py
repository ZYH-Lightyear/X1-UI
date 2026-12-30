"""Offline unit, flange compensation, dynamic profile, console HTTP, and AST tests for ``methods.riemann``."""

from __future__ import annotations

import ast
import base64
from dataclasses import replace
import http.client
import io
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pytest

from x1_core.services import load_services_config, resolve_repo_root

if not load_services_config().riemann_source.exists():
    pytest.skip(
        "Optional third_party/riemann-rua checkout not present",
        allow_module_level=True,
    )

from methods.riemann.console import make_console_server
from methods.riemann.recorder import composite
from methods.riemann.run_task import preview
from methods.riemann.x1_io import (
    GRASP_REACH,
    HeadDepth,
    X1Observation,
    compensate_upstream_flange_advance,
    format_camera_calibration_label,
    slide,
)
from x1_core.backend import X1RobotBackend, export_letterbox_observation
from x1_core.profile import load_profile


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


def _make_backend_sample() -> tuple[dict[str, Image.Image], dict[str, Any], dict[str, Any]]:
    preview_file = REPO_ROOT / "apps" / "control_hub" / "preview" / "samples.json"
    info = json.loads(preview_file.read_text(encoding="utf-8"))[0]["info"]
    images = {
        "head": Image.new("RGB", (448, 252), (160, 60, 50)),
        "left_wrist": Image.new("RGB", (448, 252), (50, 160, 60)),
        "right_wrist": Image.new("RGB", (448, 252), (60, 50, 160)),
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
                "grasped": False,
                "running": False,
            },
        },
        "joints": list(info["motor_angles_rad"]),
        "sequence": "7925611",
        "head_pair_timestamp_ns": 555666777,
    }
    depth_cal = load_profile("x1_311_v3").load_depth_calibration()["intrinsics"]
    mm = np.full((352, 640), 750, dtype=np.uint16)
    mm[10, 10] = 0
    buf = io.BytesIO()
    images["head"].save(buf, format="JPEG")
    packet = {
        "jpg": np.frombuffer(buf.getvalue(), dtype=np.uint8),
        "mm": mm,
        "stamp": np.array(555666777, dtype=np.int64),
        "intrinsics": np.array(
            [depth_cal["fx"], depth_cal["fy"], depth_cal["cx"], depth_cal["cy"]],
            dtype=np.float64,
        ),
    }
    return images, obs, packet


def test_dynamic_machine_id_camera_calibration_and_0145m_flange_compensation(
    tmp_path: Path,
) -> None:
    p311 = load_profile("x1_311_v3")
    p106 = load_profile("x1_106_v2")
    custom_cam = p311.load_camera_calibration()
    custom_cam["machine_id"] = "robot-999-lab"
    custom_cam_path = tmp_path / "custom_cam.json"
    custom_cam_path.write_text(json.dumps(custom_cam), encoding="utf-8")
    p_custom = replace(
        p311,
        machine_id="robot-999-lab",
        calibrations=replace(p311.calibrations, camera_calibration_path=custom_cam_path),
    )

    assert format_camera_calibration_label(p311.machine_id, rgbd=True) == f"X1 {p311.machine_id} RGB-D"
    assert format_camera_calibration_label(p106.machine_id, rgbd=False) == f"X1 {p106.machine_id} RGB"
    assert format_camera_calibration_label(p_custom.machine_id, rgbd=True) == "X1 robot-999-lab RGB-D"

    # Verify exact 0.145 m upstream flange advance compensation
    assert GRASP_REACH == pytest.approx(0.145)
    sample = _make_backend_sample()
    robot = X1RobotBackend(p_custom, live=False, sample=sample)
    obs_dir = tmp_path / "obs_custom"
    exported = export_letterbox_observation(
        obs_dir, "Stack red on blue", robot, profile=p_custom
    )
    assert exported["machine_id"] == "robot-999-lab"

    left_tcp = np.asarray(exported["arms"]["left"]["tcp"], dtype=float)
    virtual_flange = compensate_upstream_flange_advance(left_tcp)
    # Upstream RobotHost advances virtual flange by +GRASP_REACH along local +X
    np.testing.assert_allclose(
        slide(virtual_flange, GRASP_REACH), left_tcp, atol=1e-12
    )
    np.testing.assert_allclose(
        left_tcp[:3, 3] - virtual_flange[:3, 3],
        GRASP_REACH * left_tcp[:3, 0],
        atol=1e-12,
    )

    # Open full X1Observation session against upstream RoboDojoSession & verify task card + HeadDepth
    rec = SimpleNamespace(event=lambda *a: None, state=lambda *a: None)
    session = X1Observation(obs_dir, profile=p_custom)
    session.open(None, rec, lambda *a: None)
    card_text, used = session.card(None)
    assert used["camera_calibration"] == "X1 robot-999-lab RGB-D"
    assert "Registered head depth is available" in card_text
    assert used["prompt_variant"] == "x1"

    # Also test observation.json machine_id derivation when profile=None (remote H20 case)
    remote_session = X1Observation(obs_dir)
    remote_session.open(None, rec, lambda *a: None)
    _, remote_used = remote_session.card(None)
    assert remote_used["camera_calibration"] == "X1 robot-999-lab RGB-D"

    # Verify HeadDepth letterbox unmapping: padding pixel -> None + warning; center pixel -> valid 3D Spot
    assert isinstance(session.host.depth, HeadDepth)
    pad_spot = session.host.depth.spot((320, 10))
    assert pad_spot.xyz is None and pad_spot.warning is not None
    center_spot = session.host.depth.spot((320, 240))
    assert center_spot.xyz is not None and center_spot.warning is None

    # RGB-only session without head_mm.npy
    rgb_dir = tmp_path / "obs_rgb_only"
    cam_106 = p311.load_camera_calibration()
    cam_106["machine_id"] = p106.machine_id
    cam_106_path = tmp_path / "cam_106.json"
    cam_106_path.write_text(json.dumps(cam_106), encoding="utf-8")
    p106_as_v3 = replace(
        p311,
        machine_id=p106.machine_id,
        calibrations=replace(p311.calibrations, camera_calibration_path=cam_106_path),
    )
    robot_no_depth = X1RobotBackend(
        p106_as_v3,
        live=False,
        sample=(sample[0], sample[1], None),
    )
    export_letterbox_observation(rgb_dir, "Inspect", robot_no_depth, profile=p106_as_v3)
    rgb_session = X1Observation(rgb_dir)
    rgb_session.open(None, rec, lambda *a: None)
    rgb_card, rgb_used = rgb_session.card(None)
    assert rgb_used["camera_calibration"] == f"X1 {p106.machine_id} RGB"
    assert "RGB-only snapshot" in rgb_card


def test_run_task_preview_and_verify_official_and_recorder_composite(
    tmp_path: Path,
) -> None:
    profile = load_profile("x1_311_v3")
    robot = X1RobotBackend(profile, live=False, sample=_make_backend_sample())

    goto_prev = preview(
        robot,
        {
            "tool": "goto",
            "args": ["left", [0.2, 0.3, 0.85]],
            "kwargs": {"pitch": 90, "yaw": 180, "roll": 0, "grip": "open"},
        },
    )
    assert goto_prev["status"] == "preview"
    assert goto_prev["executed"] is False
    assert "XquatMoveReq" in goto_prev["request"]

    swing_prev = preview(
        robot,
        {"tool": "goto", "args": ["left", [0.2, 0.3, 0.85]], "kwargs": {"path": "swing"}},
    )
    assert swing_prev["status"] == "intent only"

    grip_prev = preview(
        robot, {"tool": "gripper", "args": ["right", "close"], "kwargs": {}}
    )
    assert grip_prev["status"] == "preview"
    assert grip_prev["request"]["SetGripperReq"]["angle"] == 0.0

    comp = composite(robot.images)
    assert comp.shape == (504, 1344, 3)


def test_riemann_console_http_routes_and_range_requests(tmp_path: Path) -> None:
    run_id = "task-20261225-123000-111222"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    events_content = (
        json.dumps({"time": 100.0, "task": "Stack blocks", "live": False})
        + "\n"
        + json.dumps({"time": 101.0, "inference_start": 1, "sequence": "7925611"})
        + "\n"
        + json.dumps({"time": 102.0, "ended": True})
        + "\n"
    )
    (run_dir / "events.jsonl").write_text(events_content, encoding="utf-8")

    server = make_console_server(runs_dir=tmp_path, port=0, host="127.0.0.1")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_port
    host_hdr = f"127.0.0.1:{port}"

    def get(path: str, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", path, headers={"Host": host_hdr, **(headers or {})})
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    try:
        code, _ = get("/api/runs", headers={"Host": "evil.example:8788"})
        assert code == 403
        code, html = get("/")
        assert code == 200 and b"<!doctype html>" in html.lower()
        code, raw = get("/api/runs")
        assert code == 200 and json.loads(raw)[0]["id"] == run_id
        code, raw = get(f"/api/run/{run_id}")
        ep = json.loads(raw)
        assert code == 200 and ep["meta"]["task"] == "Stack blocks" and len(ep["steps"]) == 1
        code, partial = get(
            f"/media/{run_id}/events.jsonl", headers={"Range": "bytes=0-15"}
        )
        assert code == 206 and len(partial) == 16
        code, _ = get(
            f"/media/{run_id}/events.jsonl", headers={"Range": "bytes=999999-10"}
        )
        assert code == 416
    finally:
        server.shutdown()
        server.server_close()


def test_riemann_ast_zero_cross_method_imports_and_zero_hardcoding() -> None:
    forbidden_methods = {"nativerua", "roboapi", "ora", "pear"}
    for path in sorted((REPO_ROOT / "methods" / "riemann").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        assert "sys.path" not in source, f"sys.path hack in {path}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    assert parts[0] not in {"apps", "integration"}, f"{path}: {alias.name}"
                    if parts[0] == "methods" and len(parts) > 1:
                        assert parts[1] not in forbidden_methods, f"{path}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                assert parts[0] not in {"apps", "integration"}, f"{path}: {node.module}"
                if parts[0] == "methods" and len(parts) > 1:
                    assert parts[1] not in forbidden_methods, f"{path}: {node.module}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for bad in _forbidden_literals():
                    assert bad not in node.value, f"Hardcoded {bad!r} in {path}:{node.lineno}"
