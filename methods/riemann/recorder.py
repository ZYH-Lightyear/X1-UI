"""Asynchronous per-episode camera video recorder querying Control Hub ``/monitor``."""

from __future__ import annotations

from collections.abc import Mapping
import io
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from x1_core.backend.monitor import MonitorClient
from x1_core.services import ServiceConfig


FPS = 2


def composite(images: Mapping[str, Image.Image]) -> np.ndarray:
    head = images["head"].convert("RGB").resize((896, 504), Image.Resampling.BILINEAR)
    left = (
        images["left_wrist"]
        .convert("RGB")
        .resize((448, 252), Image.Resampling.BILINEAR)
    )
    right = (
        images["right_wrist"]
        .convert("RGB")
        .resize((448, 252), Image.Resampling.BILINEAR)
    )
    return np.hstack(
        (
            np.asarray(head, dtype=np.uint8),
            np.vstack(
                (
                    np.asarray(left, dtype=np.uint8),
                    np.asarray(right, dtype=np.uint8),
                )
            ),
        )
    )


def _unavailable_frame() -> np.ndarray:
    canvas = Image.new("RGB", (1344, 504), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((520, 244), "Camera feed unavailable", fill=(216, 218, 230))
    return np.asarray(canvas, dtype=np.uint8)


def _encode_jpeg_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def atomic(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


class Recorder:
    def __init__(
        self,
        folder: str | Path,
        *,
        monitor_client: MonitorClient | None = None,
        services: ServiceConfig | None = None,
    ) -> None:
        self.folder = Path(folder)
        self.monitor_client = (
            monitor_client
            if monitor_client is not None
            else MonitorClient(services=services)
        )
        self.stop = threading.Event()
        self.thread = threading.Thread(
            target=self.run, name="rua-record", daemon=True
        )
        self.meta: dict[str, Any] = {
            "status": "starting",
            "fps": FPS,
            "frames": 0,
            "missing": 0,
            "start": time.time(),
        }

    def status(self, **update: Any) -> None:
        self.meta.update(update)
        atomic(
            self.folder / "video.json", json.dumps(self.meta).encode("utf-8")
        )

    def __enter__(self) -> Recorder:
        self.thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop.set()
        self.thread.join(timeout=15)

    def run(self) -> None:
        try:
            self.encode()
        except Exception as exc:
            print("Video recording failed:", exc, flush=True)
            try:
                self.status(status="failed", error=str(exc))
            except OSError:
                pass

    def encode(self) -> None:
        ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        part = self.folder / "capture.partial.mp4"
        target = self.folder / "cameras.mp4"
        wall, origin = time.time(), time.monotonic()
        self.status(start=wall, status="recording")
        with (self.folder / "ffmpeg.log").open("wb") as err:
            proc = subprocess.Popen(
                [
                    ffmpeg,
                    "-nostdin",
                    "-v",
                    "warning",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    "1344x504",
                    "-framerate",
                    str(FPS),
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-tune",
                    "zerolatency",
                    "-crf",
                    "20",
                    "-threads",
                    "2",
                    "-pix_fmt",
                    "yuv420p",
                    "-g",
                    str(FPS * 2),
                    "-movflags",
                    "+frag_keyframe+empty_moov+default_base_moof",
                    str(part),
                ],
                stdin=subprocess.PIPE,
                stderr=err,
                start_new_session=True,
            )
            empty = _unavailable_frame()
            try:
                assert proc.stdin is not None
                while not self.stop.is_set() or not self.meta["frames"]:
                    try:
                        images, obs = self.monitor_client.observe()
                        frame = composite(images)
                        self.meta.update(
                            sequence=obs["sequence"],
                            ages=obs["image_age_s"],
                            error=None,
                        )
                    except Exception as exc:
                        frame = empty
                        self.meta.update(error=str(exc)[:200])
                    elapsed = time.monotonic() - origin
                    index = round(elapsed * FPS)
                    while self.meta["frames"] < index:
                        proc.stdin.write(empty.tobytes())
                        self.meta["frames"] += 1
                        self.meta["missing"] += 1
                    proc.stdin.write(frame.tobytes())
                    self.meta["frames"] += 1
                    self.meta["missing"] += int(frame is empty)
                    atomic(
                        self.folder / "latest.jpg", _encode_jpeg_bytes(frame)
                    )
                    self.status(updated=time.time())
                    self.stop.wait(
                        max(
                            0.0,
                            origin
                            + self.meta["frames"] / FPS
                            - time.monotonic(),
                        )
                    )
            finally:
                if proc.stdin is not None:
                    proc.stdin.close()
                if proc.wait(timeout=8):
                    raise RuntimeError("ffmpeg encode failed; see ffmpeg.log")
            subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(part),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(target),
                ],
                check=True,
                stderr=err,
                timeout=30,
            )
            part.unlink(missing_ok=True)
            self.status(
                status="saved",
                duration=self.meta["frames"] / FPS,
                end=time.time(),
            )


if __name__ == "__main__":
    import sys

    out_path = Path(sys.argv[1])
    out_path.mkdir(parents=True, exist_ok=True)
    with Recorder(out_path):
        time.sleep(5)
    print((out_path / "video.json").read_text(encoding="utf-8"))
