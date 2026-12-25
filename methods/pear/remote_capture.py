"""Executed in memory on the X1 controller via SSH. Zero installation or service restart.

``wire.py`` and ``native.py`` from ``x1_core.protocol`` are bundled by the
workstation. All onboard host/port/token/config paths are supplied in the stdin
JSON payload derived from ``RobotProfile`` — zero hardcoded addresses or paths.
Only the ``execute`` and ``cancel`` operations can write to Manipulation.
"""

from __future__ import annotations

from collections.abc import Mapping
import importlib.machinery
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import time
from typing import Any
import zipfile

try:
    from x1_core.protocol.native import Native
    from x1_core.protocol.wire import WS, mp_pack, mp_unpack
except ImportError:
    from native import Native  # type: ignore[no-redef]
    from wire import WS, mp_pack, mp_unpack  # type: ignore[no-redef]


def _import_camera_gst(camera_python_path: str) -> Any:
    try:
        import camera_gst  # type: ignore[import-not-found]

        return camera_gst
    except ImportError:
        spec = importlib.machinery.PathFinder.find_spec("camera_gst", [camera_python_path])
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot locate camera_gst under {camera_python_path!r}") from None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["camera_gst"] = mod
        spec.loader.exec_module(mod)
        return mod


def observe_native(client: Native) -> dict[str, Any]:
    return {
        "server_boot_id": client.boot,
        "status": client.request("get_status"),
        "robot_info": client.request("get_robot_info"),
        "robot_monotonic_ns": time.monotonic_ns(),
    }


def healthy(obs: Mapping[str, Any], *, expected_motor_count: int = 21) -> None:
    s, r = obs["status"], obs["robot_info"]
    if not s.get("controller_available") or s.get("actions") or s.get("actions_truncated"):
        raise RuntimeError("Controller unavailable or busy")
    if s.get("hold_requested") or s.get("cancel_requested"):
        raise RuntimeError("Controller hold/cancel active")
    if r.get("sensor_stale", True) or r.get("controller_running", True):
        raise RuntimeError("Stale sensors or active motion")
    valid = r.get("motor_angles_valid", [])
    if r.get("stability_status") != "stable" or len(valid) != expected_motor_count or not all(valid):
        raise RuntimeError("Invalid motors or unstable posture")
    if len(r.get("arms", [])) != 2 or any(
        a.get("faulted", True)
        or a.get("disabled", True)
        or a.get("running", True)
        or a.get("servo_active", True)
        or a.get("teach_mode_enabled", True)
        for a in r["arms"]
    ):
        raise RuntimeError("Arm unavailable, busy or in teach mode")


def app_frame(
    *,
    host: str,
    app_port: int,
    app_ws_path: str,
    runtime_config_path: str,
) -> dict[str, Any]:
    limit = 32 * 1024 * 1024
    cfg_text = Path(runtime_config_path).read_text(encoding="utf-8")
    match = re.search(r'^debug_password\s*=\s*"([^"]*)"', cfg_text, re.M)
    if match is None:
        raise RuntimeError("App debug_password not found in controller runtime configuration")
    password = match.group(1)
    w = WS(host, app_port, path=app_ws_path, timeout=12.0, max_message_bytes=limit)

    def exchange(seq: int, kind: str, payload: Any) -> Any:
        w.send_binary(mp_pack({"type": kind, "seq": seq, "payload": payload}, max_bytes=limit))
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            raw = mp_unpack(w.recv(), max_bytes=limit)
            env, attachments = (raw[0], raw[1:]) if isinstance(raw, list) else (raw, [])
            if env.get("seq") != seq:
                continue

            def hydrate(v: Any) -> Any:
                if isinstance(v, dict):
                    if set(v) == {"index", "size"}:
                        data = attachments[v["index"]]
                        if len(data) != v["size"]:
                            raise ValueError("Attachment size mismatch")
                        return data
                    return {k: hydrate(x) for k, x in v.items()}
                return [hydrate(x) for x in v] if isinstance(v, list) else v

            if kind == "hello":
                if env["type"] != "hello_ok":
                    raise RuntimeError("App authentication failed")
                return None
            p = env["payload"]
            if not p.get("success"):
                raise RuntimeError(str(p.get("error")))
            return hydrate(mp_unpack(hydrate(p["data"]), max_bytes=limit))
        raise TimeoutError("App capture timeout")

    try:
        exchange(1, "hello", {"password": password})
        return exchange(
            2,
            "call_service",
            {
                "path": "frame_context/capture_synced_raw_frame",
                "data": mp_pack(
                    {
                        "require_types": ["HeadImage", "Depth", "RobotState"],
                        "camera_domains": ["Head"],
                        "depth_domains": ["Head"],
                        "force_head_cam_extrinsic_in_base_link": True,
                    },
                    max_bytes=limit,
                ),
            },
        )["frames"][0]
    finally:
        w.close()


def jpeg(y: Any, uv: Any = None) -> bytes:
    import cv2
    import numpy as np

    nv12 = np.vstack((y, uv)) if uv is not None else y
    bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return data.tobytes()


def npy(a: Any) -> bytes:
    import numpy as np

    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return buf.getvalue()


def head_capture(args: Mapping[str, Any]) -> dict[str, bytes]:
    import numpy as np

    f = app_frame(
        host=args["host"],
        app_port=int(args["app_port"]),
        app_ws_path=str(args.get("app_ws_path", "/")),
        runtime_config_path=str(args["app_runtime_config_path"]),
    )
    camera, depth, geo = f["cameras"]["head"], f["depth"]["head"], f["geometry"]["head"]
    if not camera["valid"] or not depth["valid"] or not geo["valid"]:
        raise RuntimeError("Head frame invalid")
    if (
        camera["frame_id"] != depth["frame_id"]
        or camera["source_timestamp_ns"] != depth["source_timestamp_ns"]
    ):
        raise RuntimeError("Head RGB/depth mismatch")
    if depth["encoding"] != "float32_m":
        raise RuntimeError("Unexpected head depth encoding")
    w, h = camera["image_width"], camera["image_height"]
    raw = np.frombuffer(f["images"]["head"]["left_nv12"], np.uint8).reshape(h * 3 // 2, w)
    z = np.frombuffer(f["depth_payload"]["head"]["depth_data"], "<f4").reshape(
        depth["height"], depth["width"]
    )
    sx, sy = depth["width"] / w, depth["height"] / h
    meta = {
        "camera": camera,
        "depth": depth,
        "geometry": geo,
        "robot": f["robot"],
        "intrinsics_depth": {
            k: geo[k] * (sx if k in ("fx", "cx") else sy) for k in ("fx", "fy", "cx", "cy")
        },
        "depth_unit": "m",
        "projection_convention": "deployed scaled full-image intrinsics; unvalidated registration",
        "cross_camera_hardware_sync": False,
    }
    return {
        "head/rgb.jpg": jpeg(raw),
        "head/depth.npy": npy(z),
        "head/meta.json": json.dumps(meta).encode("utf-8"),
    }


def hands_capture(args: Mapping[str, Any]) -> dict[str, bytes]:
    import numpy as np

    c = _import_camera_gst(str(args["camera_python_path"]))
    hand_pairs: Mapping[str, int] = args["hand_pairs"]
    warmup_frames = int(args.get("warmup_frames", 15))
    sync_max_delta_ns = int(args.get("sync_max_delta_ns", 2_000_000))
    files: dict[str, bytes] = {}
    for name in ("right", "left"):
        pair = int(hand_pairs[name])
        reader = c.CameraDataClient().subscribe_bundle(
            [
                c.ResourceKey(t, pair)
                for t in (
                    c.ResourceType.NV12_FULL,
                    c.ResourceType.NV12_DEPTH_INPUT,
                    c.ResourceType.DEPTH_MAP,
                )
            ]
        )
        seen: set[tuple[Any, ...]] = set()
        started = time.monotonic()
        try:
            while time.monotonic() - started < 15.0:
                f = reader.read_latest()
                if f is None:
                    time.sleep(0.03)
                    continue
                try:
                    key = f.key()
                    identity = (key.stream_id, key.capture_seq, key.pair_id)
                    seen.add(identity)
                    full = f.nv12(c.ImageProfile.FULL)
                    di = f.nv12(c.ImageProfile.DEPTH_INPUT)
                    d = f.depth()
                    cap, source = full.desc().capture, d.desc().source
                    if len(seen) < warmup_frames or abs(cap.sync_delta_ns) > sync_max_delta_ns:
                        continue
                    if (
                        cap.pair_timestamp_ns != source.pair_timestamp_ns
                        or cap.pair_timestamp_ns != di.desc().capture.pair_timestamp_ns
                    ):
                        continue
                    p = name + "/"
                    files[p + "rgb.jpg"] = jpeg(full.left().y().copy(), full.left().uv().copy())
                    files[p + "depth_rgb.jpg"] = jpeg(di.left().y().copy(), di.left().uv().copy())
                    depth = d.data().astype(np.float32) * 0.001
                    files[p + "depth.npy"] = npy(depth)
                    cam = d.desc().camera
                    meta = {
                        "pair_id": pair,
                        "optical_eye": "left",
                        "camera_id": cap.left.camera_id,
                        "stream_id": key.stream_id,
                        "capture_seq": key.capture_seq,
                        "pair_timestamp_ns": cap.pair_timestamp_ns,
                        "pair_timestamp_mono_ns": cap.pair_timestamp_mono_ns,
                        "sync_delta_ns": cap.sync_delta_ns,
                        "depth_result_id": d.desc().result_id,
                        "intrinsics_depth": {k: getattr(cam, k) for k in ("fx", "fy", "cx", "cy")},
                        "depth_unit": "m",
                        "depth_shape": list(depth.shape),
                        "depth_pixel_image": "depth_rgb.jpg",
                        "camera_to_base": None,
                        "cross_camera_hardware_sync": False,
                    }
                    files[p + "meta.json"] = json.dumps(meta).encode("utf-8")
                    break
                finally:
                    f.release()
            else:
                raise TimeoutError(name + " camera did not produce a warm synchronized frame")
        finally:
            reader.close()
    return files


def archive(files: Mapping[str, bytes]) -> None:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path, content in files.items():
            z.writestr(path, content)
    sys.stdout.buffer.write(out.getvalue())


def main() -> None:
    args = json.load(sys.stdin)
    op = args["op"]
    if op == "head":
        archive(head_capture(args))
        return
    if op == "hands":
        archive(hands_capture(args))
        return

    motor_count = int(args.get("motor_count", 21))
    n = Native(
        host=args["host"],
        port=int(args["port"]),
        ws_path=args["ws_path"],
        token_path=args["token_path"],
        timeout=2.0,
    )
    in_flight: list[str | None] = [None]

    def on_emit(evt: dict[str, Any]) -> None:
        if evt.get("event") == "accepted":
            in_flight[0] = evt.get("action_id")

    try:
        if op == "status":
            result: Any = observe_native(n)
        elif op == "cancel":
            result = n.request(
                "cancel",
                {"reason": "x1_pear_operator_stop", "arm_id": None},
                write=True,
            )
        elif op == "execute":
            before = observe_native(n)
            healthy(before, expected_motor_count=motor_count)
            if before["server_boot_id"] != args["server_boot_id"]:
                raise RuntimeError("Observation belongs to a different controller boot")
            for old, new in zip(args["reference_arms"], before["robot_info"]["arms"]):
                p, q = old["ee_xquat_in_base"], new["ee_xquat_in_base"]
                if sum((p[i] - q[i]) ** 2 for i in range(3)) ** 0.5 > 0.005:
                    raise RuntimeError("Pose changed since model observation")
                if abs(sum(p[i] * q[i] for i in range(3, 7))) < 0.999:
                    raise RuntimeError("Orientation changed since model observation")
            allowed = {"XquatMoveReq", "DualXquatMoveReq", "SetGripperReq"}
            commands = args["commands"]
            if not commands or any(len(x) != 1 or next(iter(x)) not in allowed for x in commands):
                raise ValueError("Unsupported command")
            results = []
            try:
                for command in commands:
                    healthy(observe_native(n), expected_motor_count=motor_count)
                    in_flight[0] = None
                    r = n.request(
                        "execute_manipulation",
                        command,
                        write=True,
                        timeout=90.0,
                        emit=on_emit,
                    )
                    in_flight[0] = None
                    results.append(r)
                    if r["result"].get("status") != 0:
                        raise RuntimeError("Action failed: " + json.dumps(r))
            except BaseException:
                if in_flight[0] is not None:
                    try:
                        n.request(
                            "cancel",
                            {"reason": "x1_pear_execution_failure", "arm_id": None},
                            write=True,
                            timeout=8.0,
                        )
                    except Exception:
                        pass
                raise
            result = {"results": results, "after": observe_native(n)}
        else:
            raise ValueError("Unsupported operation")
        print(json.dumps(result))
    finally:
        n.close()


if __name__ == "__main__":
    main()
