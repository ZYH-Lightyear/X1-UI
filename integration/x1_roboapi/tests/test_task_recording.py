"""No controller, host network, credentials or live task directory."""

import base64
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
from imageio_ffmpeg import get_ffmpeg_exe
from roboapi.tasks import TaskArchive

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from task_recording import TaskRecorder


class Camera:
    def read(self):
        return np.zeros((360, 640, 3), dtype=np.uint8), 0.0


def jpeg(color):
    f = io.BytesIO()
    Image.new("RGB", (640, 360), color).save(f, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(f.getvalue()).decode()


def wait_for(predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("recorder timeout")
        time.sleep(0.02)


class RecordingTests(unittest.TestCase):
    def test_console_lifecycle(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            owner = TaskArchive(root / "tasks")
            arm = dict(qpos=[1, 2, 3, 4, 5, 6, 7], ee_extforce=[4, 5, 6], gripper_angle=52, grasped=True)
            robot = dict(arms=[arm, arm], sensor_sequence=19, sensor_stale=False)
            state = dict(robot_info=robot, client_session_id="never-export-this")
            views = {
                k: dict(image=jpeg(c), capture_seq=i)
                for i, (k, c) in enumerate(zip(["ego", "left", "right"], ["red", "lime", "blue"]))
            }
            backend = SimpleNamespace(
                log_dir=root,
                lock=threading.RLock(),
                active=SimpleNamespace(accepted="9"),
                state=(state, time.monotonic()),
                images={},
            )
            rec = TaskRecorder(backend, owner.root, root / "recordings")
            rec.start()
            try:
                owner.settings(False)
                task = owner.begin("fixture", camera=Camera())
                time.sleep(0.16)
                owner.finish("ignored")
                self.assertFalse(list(rec.root.iterdir()))
                owner.settings(True)
                backend.images = {k: (v, time.monotonic()) for k, v in views.items()}
                owner.begin("fixture", camera=Camera())
                step = root / "chunk-1234.json"
                step.write_text("{}")
                event = dict(event="task_chunk_prepared", path=str(step), time_unix=time.time())
                (root / "execution.jsonl").write_text('{"time_unix":0}\n' + json.dumps(event) + "\n")
                wait_for(lambda: rec.status.get("frames", 0) >= 4)
                owner.finish("action interrupted")
                wait_for(lambda: rec.status["state"] == "idle")
                backend.images.pop("right")
                owner.begin("fixture", camera=Camera())
                wait_for(lambda: rec.status.get("frames", 0) >= 2)
                owner.finish("stopped")
                wait_for(lambda: rec.status["state"] == "idle")
            finally:
                rec.close()
                owner.close()
            base = rec.root / task["id"]
            self.assertEqual(sorted(p.name for p in base.iterdir()), ["run-0002", "run-0003"])
            p = base / "run-0002"
            meta = json.loads((p / "run.json").read_text())
            self.assertEqual(meta["status"], "ready", meta)
            self.assertEqual(meta["stop_reason"], "action interrupted")
            self.assertEqual(json.loads((p / "execution.jsonl").read_text()), event)
            self.assertTrue((p / "chunks" / step.name).is_file())
            self.assertNotIn("never-export-this", (p / "frames.jsonl").read_text())
            rows = list(csv.DictReader((p / "telemetry.csv").read_text().splitlines()))
            self.assertEqual(len(rows), meta["frames"])
            self.assertEqual(
                [rows[0][k] for k in ("left_j2_rad", "right_fz_N", "right_opening", "action_id")],
                ["2", "6", "52", "9"],
            )
            for name in ("head", "left_wrist", "right_wrist", "combined"):
                width, height = (1920, 720) if name == "combined" else (640, 360)
                raw = subprocess.check_output(
                    [
                        get_ffmpeg_exe(),
                        "-v",
                        "error",
                        "-i",
                        str(p / (name + ".mp4")),
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-",
                    ]
                )
                self.assertEqual(len(raw), width * height * 3 * len(rows))
                if name == "combined":
                    img = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)[0]
                    self.assertEqual(
                        [int(img[y, x].argmax()) for x, y in [(600, 330), (1600, 120), (1600, 600)]],
                        [0, 1, 2],
                    )
            extra = base / "run-0003"
            self.assertEqual((extra / "execution.jsonl").read_text(), "")
            meta = json.loads((extra / "run.json").read_text())
            self.assertEqual(meta["status"], "ready", meta)
            self.assertEqual(meta["frames"], meta["missing_frames"]["right_wrist"])
