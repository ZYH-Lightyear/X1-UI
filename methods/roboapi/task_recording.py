"""Passive per-run capture for RoboAPI 0.5 dual-console. Never calls a robot API."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
from functools import lru_cache
import io
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any


FPS = 10
VIEWS = {"ego": "head", "left": "left_wrist", "right": "right_wrist"}
LOG = logging.getLogger("x1.recording")


def save_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_task(tasks: Path) -> dict[str, Any] | None:
    """Official settings and metadata are both published by atomic rename."""
    try:
        key = json.loads((tasks / "settings.json").read_text(encoding="utf-8")).get("current_id")
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
            return None
        task = json.loads((tasks / key / "metadata.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if task.get("id") == key and task["active"] and task.get("recording") == "recording":
        return task
    return None


def snapshot(backend: Any) -> tuple[float, float, dict[str, Any], Any, Any]:
    with backend.lock:
        flight = backend.active
        return (
            time.time(),
            time.monotonic(),
            dict(backend.images),
            backend.state,
            getattr(flight, "accepted", None),
        )


@lru_cache(maxsize=1)
def blank_jpeg() -> bytes:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (640, 360), "#182630")
    ImageDraw.Draw(img).text((255, 175), "NO FRESH FRAME", fill="white")
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


def telemetry(state: Any, now: float) -> dict[str, Any]:
    row: dict[str, Any] = {}
    if state is None:
        return row
    data, received = state
    info = data["robot_info"]
    row.update(
        sensor_sequence=info.get("sensor_sequence"),
        sample_timestamp_ns=info.get("sample_timestamp_ns"),
        state_age_s=round(now - received, 5),
        sensor_stale=info.get("sensor_stale"),
        server_boot_id=data.get("server_boot_id"),
        motor_angles_rad=info.get("motor_angles_rad"),
    )
    for side, arm in zip(("left", "right"), info["arms"]):
        row[side] = {
            key: arm.get(key)
            for key in (
                "qpos",
                "ee_xquat_in_base",
                "gripper_angle",
                "grasped",
                "ee_extforce",
                "faulted",
                "running",
            )
        }
    return row


def csv_row(frame: dict[str, Any]) -> dict[str, Any]:
    state = frame["state"]
    row = {
        key: frame[key]
        for key in ("frame", "video_s", "time_unix", "action_id", "repeated_sample")
    }
    for k in ("sensor_sequence", "state_age_s", "sensor_stale"):
        row[k] = state.get(k)
    for name, cam in frame["cameras"].items():
        row[name + "_seq"] = cam.get("capture_seq")
        row[name + "_age_s"] = cam.get("age_s")
        row[name + "_blank"] = cam["blank"]
    for side in ("left", "right"):
        arm = state.get(side, {})
        row[side + "_opening"] = arm.get("gripper_angle")
        row[side + "_grasped"] = arm.get("grasped")
        for field, labels in (
            ("qpos", [f"j{i}_rad" for i in range(1, 8)]),
            ("ee_extforce", ["fx_N", "fy_N", "fz_N"]),
        ):
            vals = arm.get(field) or []
            for idx, label in enumerate(labels):
                row[side + "_" + label] = vals[idx] if idx < len(vals) else None
    return row


class Run:
    def __init__(self, root: Path, task: dict[str, Any], log_dir: Path) -> None:
        self.start = task["updated_at"]
        self.folder = root / task["id"] / f"run-{task['runs']:04d}"
        if self.folder.exists():
            self.folder = self.folder.with_name(self.folder.name + f"-part-{time.time_ns()}")
        self.folder.mkdir(parents=True)
        self.log_dir = log_dir
        self.meta: dict[str, Any] = {
            k: task.get(k) for k in ("id", "runs", "instruction", "model", "source")
        }
        self.meta.update(
            start_unix=self.start,
            fps=FPS,
            hardware_synchronized=False,
            layout="head left, left_wrist upper right, right_wrist lower right",
            missing_frames={name: 0 for name in VIEWS.values()},
        )
        self.n = 0
        self.writer: csv.DictWriter[str] | None = None
        with ExitStack() as stack:

            def open_file(name: str, mode: str) -> Any:
                return stack.enter_context((self.folder / name).open(mode))

            self.feeds = {name: open_file(name + ".mjpeg", "wb") for name in VIEWS.values()}
            self.frames = open_file("frames.jsonl", "w")
            self.csv = open_file("telemetry.csv", "w")
            self.save("recording")
            self.files = stack.pop_all()

    def save(self, phase: str, error: str | None = None) -> None:
        self.meta.update(status=phase, error=error, frames=self.n, duration_s=self.n / FPS)
        save_json(self.folder / "run.json", self.meta)

    def write(self, sample: tuple[float, float, dict[str, Any], Any, Any], repeat: bool = False) -> None:
        wall, now, images, state, action = sample
        frame: dict[str, Any] = {
            "frame": self.n,
            "video_s": self.n / FPS,
            "time_unix": wall,
            "action_id": action,
            "repeated_sample": repeat,
            "state": telemetry(state, now),
            "cameras": {},
        }
        for source, name in VIEWS.items():
            image, received = images.get(source, ({}, now))
            cam = {
                k: image.get(k)
                for k in (
                    "capture_seq",
                    "pair_timestamp_ns",
                    "pair_timestamp_mono_ns",
                    "source_age_s",
                    "stream_id",
                    "pair_id",
                )
            }
            age = now - received + image.get("source_age_s", 0)
            jpg: bytes | None = None
            if image and age <= 1.0:
                try:
                    raw = base64.b64decode(image["image"].split(",", 1)[-1], validate=True)
                    if raw.startswith(b"\xff\xd8") and raw.endswith(b"\xff\xd9"):
                        jpg = raw
                except (KeyError, ValueError):
                    pass
            cam.update(age_s=round(age, 5) if image else None, blank=jpg is None)
            self.meta["missing_frames"][name] += int(jpg is None)
            frame["cameras"][name] = cam
            self.feeds[name].write(jpg or blank_jpeg())
        self.frames.write(json.dumps(frame, separators=(",", ":")) + "\n")
        row = csv_row(frame)
        if not self.n:
            self.writer = csv.DictWriter(self.csv, fieldnames=list(row))
            self.writer.writeheader()
        assert self.writer is not None
        self.writer.writerow(row)
        self.n += 1
        if self.n % FPS == 0:
            self.frames.flush()
            self.csv.flush()

    def archive_actions(self, end: float) -> None:
        path = self.log_dir / "execution.jsonl"
        (self.folder / "chunks").mkdir(exist_ok=True)
        count = 0
        with (self.folder / "execution.jsonl").open("wb") as out:
            if path.exists():
                with path.open("rb") as src:
                    for line in src:
                        if not line.endswith(b"\n"):
                            continue
                        event = json.loads(line)
                        if not (self.start <= event["time_unix"] <= end):
                            continue
                        out.write(line)
                        if event.get("event") == "task_chunk_prepared":
                            name = Path(event["path"]).name
                            if re.fullmatch(r"chunk-[a-f0-9]+\.json", name):
                                shutil.copyfile(self.log_dir / name, self.folder / "chunks" / name)
                                count += 1
        self.meta["action_blocks"] = count

    def finish(self, end: float, tasks: Path, reason: str | None = None) -> None:
        try:
            self.files.close()
            self.meta["end_unix"] = end
            try:
                task = json.loads((tasks / self.meta["id"] / "metadata.json").read_text(encoding="utf-8"))
                if task["runs"] == self.meta["runs"] and not task["active"]:
                    self.meta.update(stop_reason=task.get("stop_reason"), end_unix=task["updated_at"])
            except FileNotFoundError:
                pass
            self.save("encoding")
            try:
                self.archive_actions(self.meta["end_unix"])
            except Exception as exc:
                LOG.exception("Could not export all actions")
                reason = f"Action export incomplete: {exc}"
            if self.n:
                encode(self.folder)
            self.save("partial" if reason else "ready", reason)
        except Exception as exc:
            LOG.exception("Recording incomplete: %s", self.folder)
            self.save("error", str(exc)[-500:])


def _resolve_ffmpeg_exe() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


def encode(folder: Path) -> None:
    """One background ffmpeg pass. Preserve source JPEG streams if encoding fails."""
    args = [
        _resolve_ffmpeg_exe(),
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-xerror",
        "-filter_complex_threads",
        "1",
    ]
    inputs = [folder / (name + ".mjpeg") for name in VIEWS.values()]
    for path in inputs:
        args += ["-threads", "1", "-f", "mjpeg", "-framerate", str(FPS), "-i", str(path)]
    args += [
        "-filter_complex",
        "[0:v]scale=1280:720,setsar=1[h];[1:v]scale=640:360,setsar=1[l];"
        "[2:v]scale=640:360,setsar=1[r];[l][r]vstack[w];[h][w]hstack[combo]",
    ]
    outputs: list[Path] = []
    for name, stream in zip([*VIEWS.values(), "combined"], ["0:v", "1:v", "2:v", "[combo]"]):
        out = folder / (name + ".partial.mp4")
        outputs.append(out)
        args += [
            "-map",
            stream,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ]
    ret = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=1800)
    if ret.returncode or not all(p.is_file() and p.stat().st_size for p in outputs):
        raise RuntimeError("Video export failed: " + ret.stderr.decode(errors="replace")[-400:])
    for p in outputs:
        p.replace(folder / p.name.replace(".partial", ""))
    for p in inputs:
        p.unlink()


class TaskRecorder:
    """Only observes existing caches. A broken recorder must not stall Stop or inference."""

    def __init__(self, backend: Any, tasks: str | Path, root: str | Path) -> None:
        self.backend = backend
        self.tasks = Path(tasks)
        self.root = Path(root)
        self.stop = threading.Event()
        self.status: dict[str, Any] = {"state": "idle", "root": str(self.root)}
        self.thread = threading.Thread(target=self.watch, name="x1-recorder", daemon=True)

    def start(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.thread.start()

    def close(self) -> None:
        self.stop.set()
        self.thread.join()

    def watch(self) -> None:
        active = None
        run: Run | None = None
        previous = None
        origin = 0.0
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="x1-video") as pool:
            while not self.stop.is_set():
                try:
                    task = read_task(self.tasks)
                    key = (task["id"], task["runs"]) if task else None
                    if key != active:
                        if run is not None:
                            pool.submit(run.finish, time.time(), self.tasks)
                            run = None
                        active = key
                        if task:
                            run = Run(self.root, task, self.backend.log_dir)
                            origin = time.monotonic()
                            previous = None
                            self.status = {"state": "recording", "path": str(run.folder)}
                        else:
                            self.status = {"state": "idle", "root": str(self.root)}
                    if run is not None:
                        sample = snapshot(self.backend)
                        if run.n % FPS == 0 and shutil.disk_usage(self.root).free < 512 * 1024**2:
                            raise OSError("Recording stopped: less than 512 MiB free")
                        tick = round((sample[1] - origin) * FPS)
                        if tick - run.n > FPS * 5:
                            raise RuntimeError("Recording clock gap over five seconds")
                        while previous is not None and run.n < tick:
                            run.write(previous, repeat=True)
                        if run.n <= tick:
                            run.write(sample)
                            previous = sample
                            self.status = {**self.status, "frames": run.n}
                        self.stop.wait(max(0.001, origin + run.n / FPS - time.monotonic()))
                    else:
                        self.stop.wait(0.05)
                except Exception as exc:
                    LOG.exception("Recorder error; control remains independent")
                    self.status = {"state": "error", "error": str(exc)[:300]}
                    if run is not None:
                        pool.submit(run.finish, time.time(), self.tasks, str(exc))
                        run = None
                    self.stop.wait(0.5)
            if run is not None:
                pool.submit(run.finish, time.time(), self.tasks, "Adapter shut down during run")
