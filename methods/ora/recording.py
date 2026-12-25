"""Local, opt-in 5 FPS Ora review recording. Never opens a KSystem session or issues a POST."""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
from datetime import datetime
import json
import logging
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time
from typing import Any
import urllib.request

import msgpack
from PIL import Image

from methods.ora.bridge import KEYS, SIDES, station_images, unpack_message
from methods.ora.recording_view import SIZE, Review
from x1_core.services import load_services_config


FPS = 5
ENV_ORA_RECORDINGS_DIR = "X1_ORA_RECORDINGS_DIR"
MODEL_TYPES = {
    "start_episode",
    "episode_started",
    "episode_closed",
    "pilot",
    "route",
    "text_delta",
    "text_done",
    "chat_started",
    "user_chat",
    "action_chunk",
    "task_done",
    "error",
    "observation_status",
}
FIELDS = (
    "type",
    "turn_id",
    "observation_seq",
    "route",
    "prompt",
    "text",
    "message",
    "on",
    "speed",
    "reason",
    "status",
    "timing",
    "token_ids",
    "capture_time_ns",
    "action_space_id",
    "code",
)


def resolve_default_recordings_dir() -> Path:
    override = os.environ.get(ENV_ORA_RECORDINGS_DIR, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return load_services_config().resolve_data_subdir("ora", "recordings")


def decode_event(channel: str, raw: Any) -> dict[str, Any] | None:
    """Read a copy before Pilot consumes the message. Exclude images and credentials."""
    if not isinstance(raw, bytes):
        return None
    if channel == "model":
        m = msgpack.unpackb(raw, raw=False)
        if m.get("type") not in MODEL_TYPES:
            return None
        event = {k: m[k] for k in FIELDS if k in m}
        if m["type"] == "action_chunk":
            event["actions"] = unpack_message(raw)["actions"].tolist()
        return event
    if b"exec_metrics" in raw or b"\xa5error" in raw[:100]:
        m = msgpack.unpackb(raw, raw=False)
        if "exec_metrics" in m or m.get("error"):
            metrics = m.get("exec_metrics") or {}
            return {
                "type": "receipt",
                "id": m.get("id"),
                "status": metrics.get("status"),
                "executed_steps": metrics.get("executed_steps"),
                "reason": metrics.get("reason"),
                "detail": metrics.get("detail"),
                "error": m.get("error") or metrics.get("error"),
            }
    return None


def get_local(route: str, *, base_url: str | None = None) -> dict[str, Any]:
    root = (base_url or load_services_config().roboapi_client_url).rstrip("/")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"{root}/v1/{route.lstrip('/')}", timeout=0.5) as response:
        return json.load(response)


def sample(
    get: Callable[[str], Mapping[str, Any]] = get_local,
) -> tuple[list[Image.Image] | None, dict[str, Any]]:
    # Read the ordinary preview, never the single-use Ora action anchor.
    data: dict[str, Any] = {}
    images: list[Image.Image] | None = None
    raw: list[bytes] = []
    try:
        obs = get("observation")
        meta = obs["x1_metadata"]
        raw = [base64.b64decode(obs["camera_" + k].split(",")[-1], validate=True) for k in KEYS]
        data.update(
            captures=meta["captures"],
            observation_sequence=meta["sensor_sequence"],
            camera_read_unix=time.time(),
        )
    except Exception as exc:
        data["camera_error"] = str(exc)[:150]
    try:
        info = get("diagnostics")["robot_info"]
        if info["sensor_stale"]:
            raise ValueError("stale telemetry")
        arms: dict[str, Any] = {}
        for j, side in enumerate(SIDES):
            a = info["arms"][j]
            pose = a["ee_xquat_in_base"]
            if len(pose) != 7 or not all(map(math.isfinite, [*pose, a["gripper_angle"]])):
                raise ValueError("invalid telemetry")
            arms[side] = {
                "ee_xquat_in_base": pose,
                "gripper_angle": a["gripper_angle"],
                "grasped": a.get("grasped"),
            }
        data.update(
            tcp=arms,
            sensor_sequence=info["sensor_sequence"],
            sample_timestamp_ns=info.get("sample_timestamp_ns"),
            tcp_read_unix=time.time(),
        )
    except Exception as exc:
        data["tcp_error"] = str(exc)[:150]
    if "captures" in data:
        try:
            images = [
                Image.fromarray(im).resize((624, 351), Image.Resampling.BILINEAR)
                for im in station_images(raw)
            ]
        except Exception as exc:
            data["camera_error"] = str(exc)[:150]
    return images, data


def write_json(f: Any, data: Any) -> None:
    f.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")


class Recording:
    def __init__(
        self,
        owner: str,
        prompt: str = "",
        root: str | Path | None = None,
        source: Callable[[], tuple[list[Image.Image] | None, dict[str, Any]]] = sample,
    ) -> None:
        base_root = Path(root) if root is not None else resolve_default_recordings_dir()
        self.owner = owner
        self.source = source
        self.folder = base_root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.events: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        self.frames: queue.Queue[tuple[int, list[Image.Image] | None, dict[str, Any]]] = queue.Queue(
            maxsize=5
        )
        self.start_unix, self.start = time.time(), time.monotonic()
        self.ending = threading.Event()
        self.end: float | None = None
        self.count = self.event_count = self.missing = 0
        self.state, self.error, self.gap = "recording", "", ""
        if prompt:
            self.push({"type": "start_episode", "prompt": prompt, "snapshot": True})
        self.thread = threading.Thread(target=self.run, name="x1-encoder", daemon=True)
        self.thread.start()

    def push(self, event: Mapping[str, Any]) -> None:
        if self.state == "recording":
            self.events.put({"t": time.monotonic() - self.start, **event})

    def stop(self) -> None:
        if self.state == "recording":
            self.end = time.monotonic() - self.start
            self.state = "saving"
            self.ending.set()

    def status(self) -> dict[str, Any]:
        elapsed = self.end if self.end is not None else time.monotonic() - self.start
        return {
            "state": self.state,
            "seconds": int(elapsed),
            "frames": self.count,
            "missing": self.missing,
            "folder": str(self.folder),
            "error": self.error,
            "gap": self.gap,
        }

    def capture(self) -> None:
        slot = 0
        while not self.ending.wait(max(0.0, self.start + slot / FPS - time.monotonic())):
            slot = max(slot, int((time.monotonic() - self.start) * FPS))
            try:
                images, data = self.source()
            except Exception as exc:
                images, data = None, {"source_error": str(exc)[:150]}
            try:
                self.frames.put_nowait((slot, images, data))
            except queue.Full:
                pass
            slot += 1

    def encode(self, pipe: Any, events: Any, frames: Any, transcript: Any) -> None:
        panel = Review()
        pending: dict[str, Any] | None = None
        packet: tuple[int, list[Image.Image] | None, dict[str, Any]] | None = None
        while self.end is None or self.count < max(1, math.ceil(self.end * FPS)):
            deadline = self.start + (self.count + 1) / FPS
            self.ending.wait(max(0.0, deadline - time.monotonic()))
            while packet is None or packet[0] < self.count:
                try:
                    packet = self.frames.get_nowait()
                except queue.Empty:
                    packet = None
                    break
            if packet and packet[0] == self.count:
                _, images, data = packet
                packet = None
            else:
                images, data = None, {"source_error": "no sample in slot"}
            while True:
                if pending is None:
                    try:
                        pending = self.events.get_nowait()
                    except queue.Empty:
                        break
                if pending["t"] >= (self.count + 1) / FPS:
                    break
                self.event_count += 1
                write_json(events, {"index": self.event_count, **pending})
                kind = pending["type"]
                if kind == "text_delta":
                    transcript.write(pending["text"])
                elif kind in ("start_episode", "user_chat", "chat_started", "route"):
                    header = pending.get("route", kind)
                    if header != "action":
                        transcript.write(
                            f"\n\n[{pending['t']:.3f}s] {header}  {pending.get('turn_id', '')}\n"
                        )
                    if kind in ("start_episode", "user_chat"):
                        transcript.write(pending.get("prompt") or pending.get("text", ""))
                panel.apply(pending)
                pending = None
            gaps = [k for k, ok in (("画面", images), ("TCP", data.get("tcp"))) if not ok]
            self.gap = "、".join(gaps)
            self.missing += int(bool(gaps))
            t = self.count / FPS
            im = panel.draw(t, images, data.get("tcp"))
            pipe.write(im.tobytes())
            write_json(
                frames,
                {
                    "frame": self.count,
                    "t": t,
                    "last_event": self.event_count,
                    "turn_id": panel.turn,
                    "text_turn_id": panel.text_turn,
                    **data,
                },
            )
            self.count += 1

    def run(self) -> None:
        try:
            self.folder.mkdir(parents=True, mode=0o700)
            ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
            target = self.folder / "review.mp4"
            cmd = [
                ffmpeg,
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                f"{SIZE[0]}x{SIZE[1]}",
                "-framerate",
                str(FPS),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-g",
                "10",
                "-movflags",
                "+frag_keyframe+empty_moov+default_base_moof",
                "-bf",
                "0",
                str(target),
            ]
            with (
                (self.folder / "events.jsonl").open("w", encoding="utf-8", buffering=1) as events,
                (self.folder / "frames.jsonl").open("w", encoding="utf-8", buffering=1) as frames,
                (self.folder / "transcript.txt").open("w", encoding="utf-8") as transcript,
                (self.folder / "encoder.log").open("w", encoding="utf-8") as errors,
                subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors) as proc,
            ):
                assert proc.stdin is not None
                threading.Thread(target=self.capture, name="x1-sampler", daemon=True).start()
                self.encode(proc.stdin, events, frames, transcript)
                proc.stdin.close()
                if proc.wait() or not target.stat().st_size:
                    raise RuntimeError("FFmpeg 编码失败，请查看 encoder.log")
            metadata = {
                "start_unix": self.start_unix,
                "duration_s": self.end,
                "fps": FPS,
                "size": SIZE,
                "frames": self.count,
                "missing_slots": self.missing,
                "events": self.event_count,
                "tcp": "ee_xquat_in_base [m, xyzw]",
                "actions": "5x20 L,R [delta_m, rot6d, closure]",
            }
            (self.folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            self.state = "saved"
        except Exception as exc:
            self.error = str(exc)[:180]
            self.state = "failed"
            logging.exception("X1 recording failed")
        finally:
            self.ending.set()


class Recorder:
    current: Recording | None = None

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else None

    def command(self, owner: str, command: Mapping[str, Any]) -> dict[str, Any]:
        run = self.current
        if command.get("op") == "start" and (not run or run.state in ("failed", "saved")):
            run = self.current = Recording(
                owner,
                str(command.get("prompt") or ""),
                root=self.root,
            )
        if not run:
            return {"state": "idle"}
        if command.get("op") == "stop":
            run.stop()
        return {"owner": run.owner == owner, **run.status()}

    def tap(self, owner: str, channel: str, raw: Any) -> None:
        run = self.current
        if not run or run.state != "recording" or run.owner != owner:
            return
        try:
            event = decode_event(channel, raw)
            if event:
                run.push(event)
        except Exception as exc:
            run.push({"type": "decode_error", "message": str(exc)[:150]})
