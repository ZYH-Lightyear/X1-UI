"""Render the recorded MuJoCo state at 20 fps, without H20 or KSystem."""

from pathlib import Path
import subprocess
import sys
import mujoco as mj
import numpy as np
from layout import load_model, read_layout
from scene import XML, camera_options


def movie(folder):
    states = np.load(folder / "qpos.npy", allow_pickle=False)
    layout = read_layout(folder)
    m = load_model(XML, layout)
    wrist = "left_wrist"
    if layout and layout["blocks_xy"]["red"][1] < 0:
        wrist = "right_wrist"
        # Center the external close-up on this workspace for the replay only.
        center = np.mean(list(layout["blocks_xy"].values()), axis=0)
        m.camera("detail").pos[:2] += center - [0.24, 0.19]
    options = camera_options(m)
    d = mj.MjData(m)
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
        str(folder / "replay.mp4"),
    ]
    with (
        mj.Renderer(m, height=360, width=640) as r,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc,
    ):

        def view(name):
            r.update_scene(d, camera=name, scene_option=options.get(name))
            return r.render()

        for q in states:
            d.qpos[:] = q
            mj.mj_forward(m, d)
            frame = np.vstack(
                (
                    np.hstack((view("overview"), view("detail"))),
                    np.hstack((view("head"), view(wrist))),
                )
            )
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")
    print(folder / "replay.mp4")


if __name__ == "__main__":
    movie(Path(sys.argv[1]))
