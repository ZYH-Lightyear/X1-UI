"""Offline unit, planner parity, HTTP viewer, and AST tests for ``apps.sim_mujoco``."""

from __future__ import annotations

import ast
import base64
from dataclasses import replace
import hashlib
import http.client
import io
import json
from pathlib import Path
import threading
from typing import Any

import numpy as np
from PIL import Image
import pytest

from apps.sim_mujoco.layout import LAYOUTS, NEAR_RIGHT, read_layout
from apps.sim_mujoco.paths import (
    depth_intrinsics_vector,
    resolve_sim_paths,
    resolve_sim_profile,
)
from apps.sim_mujoco.planning import capture, recorded_dispatch, request_for
from apps.sim_mujoco.request_images import (
    collect,
    index_requests,
    save,
    watch_upstream_results,
)
from apps.sim_mujoco.rua_adapter import translate
from apps.sim_mujoco.web_server import make_viewer_server
from x1_core.kinematics.transforms import (
    KinematicChain,
    grasp_pose_in_table,
    pose_to_matrix,
)
from x1_core.profile import load_profile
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


def test_sim_paths_depth_intrinsics_and_layout(tmp_path: Path) -> None:
    profile = resolve_sim_profile("x1_311_v3")
    paths = resolve_sim_paths(profile=profile)
    assert paths.data_root == REPO_ROOT / "data" / "sim_mujoco"
    assert paths.build_dir == paths.data_root / "build"
    assert paths.runs_dir == paths.data_root / "runs"
    assert paths.reports_dir == paths.data_root / "reports"

    vec_from_map = depth_intrinsics_vector(
        {"intrinsics": {"fx": 1.0, "fy": 2.0, "cx": 3.0, "cy": 4.0}}
    )
    vec_from_seq = depth_intrinsics_vector({"intrinsics": [1.0, 2.0, 3.0, 4.0]})
    assert vec_from_map == vec_from_seq == (1.0, 2.0, 3.0, 4.0)

    assert LAYOUTS["near-right"] == NEAR_RIGHT
    assert read_layout(tmp_path) is None
    (tmp_path / "layout.json").write_text(json.dumps(NEAR_RIGHT), encoding="utf-8")
    assert read_layout(tmp_path) == NEAR_RIGHT


@pytest.mark.skipif(
    not resolve_sim_paths().alignment_path.is_file(),
    reason="Optional gitignored sim_mujoco archive not present",
)
def test_planning_parity_across_all_archived_dispatches() -> None:
    profile = resolve_sim_profile("x1_311_v3")
    chain = KinematicChain.from_profile(profile)
    paths = resolve_sim_paths(profile=profile)
    alignment = json.loads(paths.alignment_path.read_text(encoding="utf-8"))

    for number in range(151, 160):
        template = capture(number, profile=profile)
        dispatch_base, cmd, expected_pkt = recorded_dispatch(number, profile=profile)
        assert expected_pkt["target_xyz"] == pytest.approx(
            alignment["dispatch"][str(number)]["packet"]["target_xyz"], abs=1e-12
        )
        snap = template["snapshot"]
        joints = (
            list(snap["arms"][0]["position"])
            + [snap["gripper_opening_percent"][0]]
            + list(snap["arms"][1]["position"])
            + [snap["gripper_opening_percent"][1]]
            + list(snap["body"]["position"])
        )
        obs = {"joints": joints}
        goal = grasp_pose_in_table(cmd["xyz"], *cmd["angles"])
        req, pkt = request_for(
            template,
            obs,
            cmd["arm"],
            goal,
            cmd["grip"],
            True,
            dispatch_base,
            1,
            0.0,
            profile=profile,
            chain=chain,
        )
        assert req["snapshot"] == template["snapshot"]
        for key in ("q_ref", "target_xyz", "target_quat"):
            np.testing.assert_allclose(pkt[key], expected_pkt[key], atol=1e-11, rtol=0)
        for field, vec in template["task"]["waypoints"][0]["arms"][0][
            "pose_in_base"
        ].items():
            np.testing.assert_allclose(
                req["task"]["waypoints"][0]["arms"][0]["pose_in_base"][field],
                vec,
                atol=1e-11,
                rtol=0,
            )
        np.testing.assert_allclose(
            req["task"]["grasp_contact_box_m"],
            template["task"]["grasp_contact_box_m"],
            atol=1e-11,
            rtol=0,
        )


def test_rua_adapter_translate_roundtrip() -> None:
    profile = resolve_sim_profile("x1_311_v3")
    assert translate("observe", {"steps": 3}, profile=profile) == {
        "op": "observe",
        "seconds": pytest.approx(0.12),
    }
    assert translate(
        "gripper", {"arm": "right", "opening": 0.0}, profile=profile
    ) == {"op": "gripper", "arm": "right", "opening": 0.0}

    xyz = [0.24, 0.13, 0.85]
    angles = [90.0, 180.0, 0.0]
    move_cmd = translate(
        "goto",
        {"arm": "left", "xyz": xyz, "angles": angles, "grip": 1.0},
        profile=profile,
    )
    assert move_cmd["op"] == "move"
    assert move_cmd["arm"] == "left"
    assert move_cmd["opening"] == 1.0
    # Verify sim_worker's inverse reconstruction recovers the exact grasp goal
    ee_grasp = profile.arms["left"].ee_to_grasp.as_matrix()  # type: ignore[union-attr]
    recovered_goal = (
        profile.table.world_from_base()
        @ pose_to_matrix(move_cmd["base_T_ee"])
        @ ee_grasp
    )
    np.testing.assert_allclose(
        recovered_goal, grasp_pose_in_table(xyz, *angles), atol=1e-12
    )


def test_request_images_and_upstream_watcher(tmp_path: Path) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (120, 30, 60)).save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    expected_key = f"{hashlib.sha256(b64.encode('ascii')).hexdigest()}.jpg"

    attempt_dir = tmp_path / "official" / "ep1" / "model" / "attempt-000001"
    attempt_dir.mkdir(parents=True)
    req_body = {
        "messages": [
            {"role": "system", "content": "sys"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                ],
            },
        ]
    }
    (attempt_dir / "request.raw.json").write_text(
        json.dumps(req_body), encoding="utf-8"
    )
    index_requests(tmp_path)
    assert (tmp_path / "model-images" / expected_key).is_file()
    assert json.loads(
        (tmp_path / "model-images" / "000001.json").read_text(encoding="utf-8")
    ) == [expected_key]

    with pytest.raises(ValueError, match="Image digest mismatch"):
        save(tmp_path, {"turn": 2, "images": ["bad.jpg"], "payload": {"bad.jpg": b64}})

    # Watcher test
    results_attempt = tmp_path / "results" / "ep1" / "model" / "attempt-000001"
    results_attempt.mkdir(parents=True)
    (results_attempt / "request.raw.json").write_text("{}", encoding="utf-8")
    (results_attempt / "http.json").write_text(
        json.dumps({"status": 200, "seconds": 1.25}), encoding="utf-8"
    )
    (results_attempt / "response.raw.json").write_text(
        json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "reasoning_content": "think",
                            "content": "",
                            "tool_calls": [
                                {"function": {"name": "python", "arguments": '{"code":"1"}'}}
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        ),
        encoding="utf-8",
    )
    emitted: list[dict[str, Any]] = []
    done = threading.Event()
    done.set()
    watch_upstream_results(tmp_path, done, emitted.append)
    assert any("inference_start" in e for e in emitted)
    assert any(e.get("tool") == "python" for e in emitted)
    _ = collect


def test_sim_viewer_http_server_routes(tmp_path: Path) -> None:
    base_paths = resolve_sim_paths()
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "sim-check-20261225-120000-000001"
    initial_dir = run_dir / "initial"
    initial_dir.mkdir(parents=True)

    np.save(run_dir / "qpos.npy", np.zeros((2, 29), dtype=np.float32))
    (run_dir / "events.jsonl").write_text(
        json.dumps({"command": {"id": 1, "op": "goto"}, "sim_s": 0.1})
        + "\n"
        + json.dumps({"action": {"id": 1, "ok": True, "holding": False}, "sim_s": 0.5})
        + "\n"
        + json.dumps({"stacked": True, "offset_mm": [1.0, 2.0, 40.0], "sim_s": 0.6})
        + "\n",
        encoding="utf-8",
    )
    (initial_dir / "observation.json").write_text(
        json.dumps(
            {
                "instruction": "Stack red on blue",
                "head_depth": {"rect": [0, 60, 640, 360]},
            }
        ),
        encoding="utf-8",
    )
    Image.new("RGB", (640, 480), (10, 20, 30)).save(initial_dir / "head.png")
    Image.new("RGB", (640, 360), (30, 40, 50)).save(initial_dir / "detail.png")
    (initial_dir / "sim_s.txt").write_text("0.0", encoding="utf-8")

    test_paths = replace(base_paths, runs_dir=runs_dir)

    class FakeSceneProvider:
        def scene_json(self) -> dict[str, Any]:
            return {"geoms": [], "faces": [], "verts": [], "nverts": 0, "nfaces": 0}

        def meshes_blob(self) -> bytes:
            return b"\x00\x01\x02\x03"

        def poses_blob(self, _p: Path) -> bytes:
            return b"\x04\x05\x06\x07"

    server = make_viewer_server(
        port=0,
        host="127.0.0.1",
        paths=test_paths,
        scene_provider=FakeSceneProvider(),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_port

    def get(path: str) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    try:
        code, html = get("/")
        assert code == 200 and b"<!doctype html>" in html.lower()
        code, raw = get("/scene")
        assert code == 200 and json.loads(raw)["nverts"] == 0
        code, raw = get("/meshes")
        assert code == 200 and raw == b"\x00\x01\x02\x03"
        code, raw = get("/runs")
        assert code == 200 and json.loads(raw)[0]["id"] == run_dir.name
        code, raw = get(f"/run/{run_dir.name}/timeline")
        tl = json.loads(raw)
        assert code == 200 and tl["stacked"] is True and tl["task"] == "Stack red on blue"
        code, raw = get(f"/run/{run_dir.name}/poses")
        assert code == 200 and raw == b"\x04\x05\x06\x07"
        code, raw = get(f"/run/{run_dir.name}/initial/detail")
        assert code == 200 and raw.startswith(b"\x89PNG")
        # Legacy letterboxed view crop recovery when raw/head.png is absent
        code, raw = get(f"/run/{run_dir.name}/initial/raw/head")
        assert code == 200
        with Image.open(io.BytesIO(raw)) as cropped:
            assert cropped.size == (640, 360)
        code, _ = get("/nonexistent")
        assert code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_sim_mujoco_ast_zero_cross_imports_and_zero_hardcoding() -> None:
    for path in sorted((REPO_ROOT / "apps" / "sim_mujoco").glob("*.py")):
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
