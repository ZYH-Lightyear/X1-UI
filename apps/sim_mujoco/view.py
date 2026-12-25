"""Passive 3D MuJoCo viewer for the initial tabletop scene or one saved run."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from apps.sim_mujoco.layout import read_layout
from apps.sim_mujoco.world import X1Sim


def view(folder: Path | None, seconds: float | None = None) -> None:
    import mujoco as mj
    import mujoco.viewer

    sim = X1Sim(layout=read_layout(folder) if folder else None)
    frames = np.load(folder / "qpos.npy", allow_pickle=False) if folder else None
    with mujoco.viewer.launch_passive(
        sim.m, sim.d, show_left_ui=False, show_right_ui=False
    ) as viewer:
        viewer.cam.lookat[:] = [0.38, 0.0, 0.68]
        viewer.cam.distance = 2.6
        viewer.cam.azimuth = 66
        viewer.cam.elevation = -22
        started = time.monotonic()
        while viewer.is_running() and (
            seconds is None or time.monotonic() - started < seconds
        ):
            if frames is not None:
                idx = int((time.monotonic() - started) * 20) % (len(frames) + 30)
                sim.d.qpos[:] = frames[min(idx, len(frames) - 1)]
                mj.mj_forward(sim.m, sim.d)
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--seconds", type=float)
    args = parser.parse_args()
    view(args.folder, args.seconds)
