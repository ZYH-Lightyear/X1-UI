"""Passive 3D viewer for the initial scene or one saved run. macOS requires mjpython."""

import argparse
from pathlib import Path
import time

import mujoco as mj
import mujoco.viewer
import numpy as np

from world import X1Sim
from layout import read_layout


def view(folder, seconds=None):
    sim = X1Sim(layout=read_layout(folder) if folder else None)
    frames = np.load(folder / "qpos.npy", allow_pickle=False) if folder else None
    with mujoco.viewer.launch_passive(
        sim.m, sim.d, show_left_ui=False, show_right_ui=False
    ) as viewer:
        viewer.cam.lookat[:] = [0.38, 0, 0.68]
        viewer.cam.distance = 2.6
        viewer.cam.azimuth = 66
        viewer.cam.elevation = -22
        t = time.monotonic()
        while viewer.is_running() and (
            seconds is None or time.monotonic() - t < seconds
        ):
            if frames is not None:
                i = int((time.monotonic() - t) * 20) % (len(frames) + 30)
                sim.d.qpos[:] = frames[min(i, len(frames) - 1)]
                mj.mj_forward(sim.m, sim.d)
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--seconds", type=float)
    args = parser.parse_args()
    view(args.folder, args.seconds)
