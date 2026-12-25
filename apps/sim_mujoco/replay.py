"""Render a recorded MuJoCo episode to ``replay.mp4`` at 20 fps."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np

from apps.sim_mujoco.layout import load_model, read_layout
from apps.sim_mujoco.paths import resolve_sim_paths
from apps.sim_mujoco.scene import build, camera_options


def movie(folder: Path) -> Path:
    import mujoco as mj

    paths = resolve_sim_paths()
    xml_path = paths.xml_path if paths.xml_path.exists() else build()
    states = np.load(folder / "qpos.npy", allow_pickle=False)
    layout = read_layout(folder)
    model = load_model(xml_path, layout)
    wrist = "left_wrist"
    if layout and layout["blocks_xy"]["red"][1] < 0:
        wrist = "right_wrist"
        center = np.mean(list(layout["blocks_xy"].values()), axis=0)
        model.camera("detail").pos[:2] += center - np.array([0.24, 0.19])
    options = camera_options(model)
    data = mj.MjData(model)
    output_mp4 = folder / "replay.mp4"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        "20",
        "-i",
        "pipe:0",
        "-an",
        "-vcodec",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    with (
        mj.Renderer(model, height=360, width=640) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc,
    ):
        assert proc.stdin is not None

        def render_view(name: str) -> np.ndarray:
            renderer.update_scene(
                data, camera=name, scene_option=options.get(name)
            )
            return renderer.render()

        for q in states:
            data.qpos[:] = q
            mj.mj_forward(model, data)
            frame = np.vstack(
                (
                    np.hstack((render_view("overview"), render_view("detail"))),
                    np.hstack((render_view("head"), render_view(wrist))),
                )
            )
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")
    return output_mp4


if __name__ == "__main__":
    print(movie(Path(sys.argv[1])))
