"""Zero-install onboard worker executed in memory on the X1 board via SSH.

Only ``rpc`` / ``rpc-stream`` with ``--allow-write`` can send control commands.
``state``, ``cameras``, and ``head-rgbd`` modes are strictly read-only.
All deployment parameters (token path, port, WS path, camera Python path,
motor count, sync thresholds) are supplied via CLI flags — zero hardcoding.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import select
import sys
import time
from typing import Any

try:
    from x1_core.protocol.native import DispatchRejected, Native, check_idle
except ImportError:  # In-memory SSH bundle alias
    from native import DispatchRejected, Native, check_idle  # type: ignore[no-redef]


ALLOWED_QUERIES = {
    "get_robot_info",
    "get_status",
    "get_presets",
    "get_robot_parameters",
    "get_teleop_profile",
}

DEFAULT_ALLOWED_VARIANTS = {
    "XquatMoveReq",
    "DualXquatMoveReq",
    "FollowXquatTrajectoryReq",
    "DualFollowXquatTrajectoryReq",
    "SetGripperReq",
    "GoHomeReq",
    "PresetWholeBodyMoveReq",
    "EnableArmReq",
    "DisableArmReq",
}


def emit(data: dict[str, Any]) -> None:
    print(json.dumps(data, separators=(",", ":"), allow_nan=False), flush=True)


def capture_age_seconds(capture_ns: int) -> float:
    """Compute frame age against CLOCK_MONOTONIC_RAW used by onboard camera_gst."""
    return (time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) - capture_ns) / 1e9


def _open_native(
    *,
    host: str,
    port: int,
    ws_path: str,
    token_path: str,
    session_id: str | None = None,
    session_boot: str | None = None,
) -> Native:
    if not token_path:
        raise ValueError("--token-path is required for KSystem Manipulation operations")
    return Native(
        session_id,
        session_boot,
        host=host,
        port=port,
        ws_path=ws_path,
        token_path=token_path,
    )


def state_loop(
    *,
    host: str,
    port: int,
    ws_path: str,
    token_path: str,
    session_id: str | None = None,
    session_boot: str | None = None,
) -> None:
    client = _open_native(
        host=host,
        port=port,
        ws_path=ws_path,
        token_path=token_path,
        session_id=session_id,
        session_boot=session_boot,
    )
    try:
        profile = client.request("get_teleop_profile")
        status: dict[str, Any] = {}
        next_status = 0.0
        while True:
            if time.monotonic() > next_status:
                status = client.request("get_status")
                next_status = time.monotonic() + 0.5
            info = client.request("get_robot_info")
            emit(
                {
                    "kind": "state",
                    "server_boot_id": client.boot,
                    "client_session_id": client.hello.get("client_session_id"),
                    "machine_id": client.hello["info"]["machine_id"],
                    "model_name": profile["model_name"],
                    "model_digest": profile["model_digest"],
                    "robot_info": info,
                    "status": status,
                    "robot_monotonic_ns": time.monotonic_ns(),
                }
            )
            time.sleep(0.05)
    finally:
        client.close()


def cameras_loop(
    pairs: dict[str, int],
    *,
    camera_python_path: str,
    width: int = 640,
    fps: float = 5.5,
    warmup_frames: int = 15,
    sync_max_delta_ns: int = 2_000_000,
    max_age_s: float = 0.5,
) -> None:
    import cv2
    import numpy as np

    if camera_python_path and camera_python_path not in sys.path:
        sys.path.insert(0, camera_python_path)
    import camera_gst as c

    readers: dict[str, Any] = {}
    seen: dict[str, int] = {}
    previous: dict[str, tuple[Any, ...] | None] = {}
    last_emit: dict[str, float] = {}
    try:
        for name, pair in pairs.items():
            readers[name] = c.CameraDataClient().subscribe_bundle(
                [c.ResourceKey(c.ResourceType.NV12_FULL, pair)]
            )
            seen[name] = 0
            previous[name] = None
            last_emit[name] = 0.0
        while True:
            for name, reader in readers.items():
                frame = reader.read_latest()
                if frame is None:
                    continue
                try:
                    k = frame.key()
                    identity = (k.stream_id, k.capture_seq, k.pair_id)
                    if identity == previous[name]:
                        continue
                    previous[name] = identity
                    seen[name] += 1
                    full = frame.nv12(c.ImageProfile.FULL)
                    cap = full.desc().capture
                    age = capture_age_seconds(cap.pair_timestamp_mono_ns)
                    if (
                        seen[name] < warmup_frames
                        or abs(cap.sync_delta_ns) > sync_max_delta_ns
                        or not (0.0 <= age < max_age_s)
                    ):
                        continue
                    if time.monotonic() - last_emit[name] < 1.0 / fps:
                        continue
                    eye = full.left()
                    nv12 = np.vstack((eye.y(), eye.uv()))
                    bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
                    source_shape = list(bgr.shape[:2])
                    if width != bgr.shape[1]:
                        height = max(1, round(bgr.shape[0] * width / bgr.shape[1]))
                        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
                    ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if not ok:
                        raise RuntimeError("JPEG encoding failed")
                    age = capture_age_seconds(cap.pair_timestamp_mono_ns)
                    if not (0.0 <= age < max_age_s):
                        continue
                    emit(
                        {
                            "kind": "camera",
                            "name": name,
                            "pair_id": k.pair_id,
                            "stream_id": k.stream_id,
                            "capture_seq": k.capture_seq,
                            "pair_timestamp_ns": cap.pair_timestamp_ns,
                            "pair_timestamp_mono_ns": cap.pair_timestamp_mono_ns,
                            "source_age_s": age,
                            "capture_clock": "CLOCK_MONOTONIC_RAW",
                            "sync_delta_ns": cap.sync_delta_ns,
                            "camera_id": cap.left.camera_id,
                            "source_shape_hw": source_shape,
                            "output_shape_hw": list(bgr.shape[:2]),
                            "image": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode(),
                        }
                    )
                    last_emit[name] = time.monotonic()
                finally:
                    frame.release()
            time.sleep(0.01)
    finally:
        for reader in readers.values():
            reader.close()


def head_rgbd_capture(
    *,
    camera_python_path: str,
    pair_id: int = 0,
    warmup_frames: int = 15,
    sync_max_delta_ns: int = 2_000_000,
    max_age_s: float = 0.5,
    timeout_s: float = 15.0,
) -> None:
    """Capture one warm, timestamp-synchronized head RGB + depth packet to stdout."""
    import cv2
    import numpy as np

    if camera_python_path and camera_python_path not in sys.path:
        sys.path.insert(0, camera_python_path)
    import camera_gst as c

    reader = c.CameraDataClient().subscribe_bundle(
        [
            c.ResourceKey(t, pair_id)
            for t in (c.ResourceType.NV12_FULL, c.ResourceType.DEPTH_MAP)
        ]
    )
    try:
        seen: set[tuple[Any, ...]] = set()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            time.sleep(0.04)
            try:
                frame = reader.read_latest()
            except c.CameraGstError:
                continue
            if frame is None:
                continue
            try:
                key = frame.key()
                seen.add((key.stream_id, key.capture_seq, key.pair_id))
                if len(seen) < warmup_frames:
                    continue
                depth_res = frame.depth()
                full = frame.nv12(c.ImageProfile.FULL)
                cap = full.desc().capture
                stamp = cap.pair_timestamp_ns
                if stamp != depth_res.desc().source.pair_timestamp_ns:
                    continue
                if abs(cap.sync_delta_ns) > sync_max_delta_ns:
                    continue
                age = capture_age_seconds(cap.pair_timestamp_mono_ns)
                if not (0.0 <= age < max_age_s):
                    continue
                eye = full.left()
                bgr = cv2.cvtColor(
                    np.vstack((eye.y().copy(), eye.uv().copy())),
                    cv2.COLOR_YUV2BGR_NV12,
                )
                ok, jpg = cv2.imencode(".jpg", bgr)
                if not ok:
                    raise RuntimeError("Head JPEG encoding failed")
                mm = depth_res.data().copy()
                cam = depth_res.desc().camera
                buf = io.BytesIO()
                np.savez_compressed(
                    buf,
                    jpg=jpg,
                    mm=mm,
                    stamp=stamp,
                    mono_stamp=cap.pair_timestamp_mono_ns,
                    sync_delta_ns=cap.sync_delta_ns,
                    intrinsics=np.array([cam.fx, cam.fy, cam.cx, cam.cy], dtype=np.float64),
                )
                sys.stdout.buffer.write(buf.getvalue())
                sys.stdout.buffer.flush()
                return
            finally:
                frame.release()
        raise TimeoutError("Timed out waiting for synchronized head RGB-D frame")
    finally:
        reader.close()


def rpc_once(
    *,
    host: str,
    port: int,
    ws_path: str,
    token_path: str,
    allow_write: bool,
    allowed_variants: set[str],
    motor_count: int,
) -> None:
    args = json.load(sys.stdin)
    method = args["method"]
    write = bool(args.get("write", False))
    if write and not allow_write:
        raise RuntimeError("Worker motion authorization absent")
    if not write and method not in ALLOWED_QUERIES:
        raise ValueError("Unsupported query")
    if write and method not in {"execute_manipulation", "cancel"}:
        raise ValueError("Unsupported control method")

    client = _open_native(host=host, port=port, ws_path=ws_path, token_path=token_path)
    try:
        if write:
            if args.get("expected_boot") != client.boot:
                raise RuntimeError("Controller identity changed")
            if method == "execute_manipulation":
                params = args["params"]
                if not isinstance(params, dict) or len(params) != 1 or next(iter(params)) not in allowed_variants:
                    raise ValueError("Unsupported manipulation variant")
                check_idle(
                    client.request("get_status"),
                    client.request("get_robot_info"),
                    require_enabled="EnableArmReq" not in params,
                    expected_motor_count=motor_count,
                )
        result = client.request(
            method,
            args.get("params"),
            write=write,
            timeout=args.get("timeout", 20),
            emit=emit,
        )
        emit({"event": "result", "data": result, "server_boot_id": client.boot})
    finally:
        client.close()


def rpc_stream_loop(
    channel: str,
    *,
    host: str,
    port: int,
    ws_path: str,
    token_path: str,
    allowed_variants: set[str],
    motor_count: int,
    session_id: str | None = None,
    session_boot: str | None = None,
) -> None:
    """One persistent native session for the lifetime of this worker. Never replay calls."""
    try:
        client = (
            _open_native(
                host=host,
                port=port,
                ws_path=ws_path,
                token_path=token_path,
                session_id=session_id,
                session_boot=session_boot,
            )
            if session_id
            else _open_native(host=host, port=port, ws_path=ws_path, token_path=token_path)
        )
    except RuntimeError as exc:
        # A clean shutdown can invalidate the saved handle. Only retry the
        # initial hello before accepting any commands. Never retry writes.
        if not session_id or str(exc) != "Controller connection rejected: session_expired":
            raise
        client = _open_native(host=host, port=port, ws_path=ws_path, token_path=token_path)

    try:
        emit(
            {
                "event": "ready",
                "server_boot_id": client.boot,
                "channel": channel,
                "client_session_id": getattr(client, "hello", {}).get("client_session_id"),
            }
        )
        last_ping = 0.0
        while True:
            readable, _, _ = select.select([sys.stdin], [], [], 0.25)
            if not readable:
                if time.monotonic() - last_ping >= 0.5:
                    client.request("get_status", timeout=3)
                    emit({"event": "heartbeat", "server_boot_id": client.boot})
                    last_ping = time.monotonic()
                continue
            line = sys.stdin.readline()
            if not line:
                break
            args = json.loads(line)
            if args.get("close"):
                break
            ident = args["id"]
            method = args["method"]
            write = bool(args.get("write", False))

            def event(value: dict[str, Any]) -> None:
                emit(dict(value, id=ident, server_boot_id=client.boot))

            try:
                if write:
                    expected = "cancel" if channel == "stop" else "execute_manipulation"
                    if method != expected:
                        raise ValueError("Method not permitted on " + channel + " channel")
                    if args.get("expected_boot") != client.boot:
                        raise RuntimeError("Controller identity changed")
                    if method == "execute_manipulation":
                        params = args["params"]
                        if (
                            not isinstance(params, dict)
                            or len(params) != 1
                            or next(iter(params)) not in allowed_variants
                        ):
                            raise ValueError("Unsupported manipulation variant")
                        status = client.request("get_status")
                        info = client.request("get_robot_info")
                        try:
                            check_idle(
                                status,
                                info,
                                require_enabled="EnableArmReq" not in params,
                                expected_motor_count=motor_count,
                            )
                        except RuntimeError as exc:
                            raise DispatchRejected(str(exc)) from exc
                        if args.get("confirm_dispatch"):
                            event({"event": "preflight_ok"})
                            ready_in, _, _ = select.select([sys.stdin], [], [], 1.0)
                            if not ready_in:
                                raise TimeoutError("Dispatch permission expired before write")
                            permission = json.loads(sys.stdin.readline())
                            if permission.get("id") != ident or permission.get("boot") != client.boot:
                                raise RuntimeError("Mismatched dispatch permission")
                            if permission.get("commit") is not True:
                                raise DispatchRejected("Withdrawn before native dispatch")
                elif method not in ALLOWED_QUERIES:
                    raise ValueError("Unsupported query")
                result = client.request(
                    method,
                    args.get("params"),
                    write=write,
                    timeout=args.get("timeout", 20),
                    emit=event,
                )
                event({"event": "result", "data": result, "server_boot_id": client.boot})
                last_ping = time.monotonic()
            except DispatchRejected as exc:
                event({"event": "not_executed", "reason": str(exc)})
                last_ping = time.monotonic()
            except Exception as exc:
                event({"event": "error", "error": str(exc)})
                # A timeout can leave a native request in flight. Do not reuse
                # or reconnect this channel, and never resend its payload.
                break
    finally:
        client.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["state", "cameras", "rpc", "rpc-stream", "head-rgbd"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8990)
    parser.add_argument("--ws-path", default="/manipulation/v1")
    parser.add_argument("--token-path", default="")
    parser.add_argument("--motor-count", type=int, default=21)
    parser.add_argument("--camera-python-path", default="/usr/app/python")
    parser.add_argument("--pairs", default="{}")
    parser.add_argument("--allow-write", action="store_true")
    parser.add_argument("--channel", choices=["action", "stop"], default="action")
    parser.add_argument("--allowed-variants", default="")
    parser.add_argument("--session-id")
    parser.add_argument("--session-boot")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-fps", type=float, default=5.5)
    parser.add_argument("--warmup-frames", type=int, default=15)
    parser.add_argument("--sync-max-delta-ns", type=int, default=2_000_000)
    parser.add_argument("--capture-max-age-s", type=float, default=0.5)
    parser.add_argument("--head-pair-id", type=int, default=0)
    parser.add_argument("--capture-timeout-s", type=float, default=15.0)
    args = parser.parse_args(argv)

    variants = (
        set(json.loads(args.allowed_variants))
        if args.allowed_variants
        else set(DEFAULT_ALLOWED_VARIANTS)
    )

    try:
        if args.mode == "state":
            state_loop(
                host=args.host,
                port=args.port,
                ws_path=args.ws_path,
                token_path=args.token_path,
                session_id=args.session_id,
                session_boot=args.session_boot,
            )
        elif args.mode == "rpc-stream":
            if not args.allow_write:
                raise RuntimeError("Persistent control authorization absent")
            rpc_stream_loop(
                args.channel,
                host=args.host,
                port=args.port,
                ws_path=args.ws_path,
                token_path=args.token_path,
                allowed_variants=variants,
                motor_count=args.motor_count,
                session_id=args.session_id,
                session_boot=args.session_boot,
            )
        elif args.mode == "cameras":
            if not (1 <= args.camera_width <= 1920) or not (0.0 < args.camera_fps <= 60.0):
                raise ValueError("Invalid camera transport settings")
            cameras_loop(
                json.loads(args.pairs),
                camera_python_path=args.camera_python_path,
                width=args.camera_width,
                fps=args.camera_fps,
                warmup_frames=args.warmup_frames,
                sync_max_delta_ns=args.sync_max_delta_ns,
                max_age_s=args.capture_max_age_s,
            )
        elif args.mode == "head-rgbd":
            head_rgbd_capture(
                camera_python_path=args.camera_python_path,
                pair_id=args.head_pair_id,
                warmup_frames=args.warmup_frames,
                sync_max_delta_ns=args.sync_max_delta_ns,
                max_age_s=args.capture_max_age_s,
                timeout_s=args.capture_timeout_s,
            )
        else:
            rpc_once(
                host=args.host,
                port=args.port,
                ws_path=args.ws_path,
                token_path=args.token_path,
                allow_write=args.allow_write,
                allowed_variants=variants,
                motor_count=args.motor_count,
            )
    except Exception as exc:
        if args.mode == "head-rgbd":
            sys.stderr.write(str(exc) + "\n")
            sys.stderr.flush()
        else:
            emit({"event": "error", "error": str(exc)})
        raise SystemExit(1)


if __name__ == "__main__":
    main()
