"""Per-episode frame snapshots, contact stacking score, and stream finalization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from x1_core.backend.observation import export_letterbox_observation


def snapshot(sim: Any, folder: Path, task: str) -> None:
    sim.refresh()
    export_letterbox_observation(folder, task, sim, profile=sim.profile)
    raw_dir = folder / "raw"
    raw_dir.mkdir(exist_ok=True)
    for name, rgb in sim.raw.items():
        Image.fromarray(rgb).save(raw_dir / f"{name}.png", compress_level=1)

    cal = sim.camera_calibration
    base_T_table = sim.profile.table.base_T_table()
    (raw_dir / "sensors.json").write_text(
        json.dumps(
            {
                **sim.obs,
                "rgb_wh": cal["source_wh"],
                "intrinsics": cal["intrinsics"],
                "base_T_camera": {
                    name: (base_T_table @ cam.world_T_camera).tolist()
                    for name, cam in sim.cams.items()
                },
                "depth_frame": "head",
                "depth_units": "mm",
                "sim_s": sim.d.time,
                "depth_intrinsics": sim.depth["intrinsics"].tolist(),
                "depth_wh": list(sim.depth["mm"].shape[::-1]),
                "start_action": sim.start_action,
            }
        ),
        encoding="utf-8",
    )
    for name in ("overview", "detail"):
        Image.fromarray(sim.render(name)).save(folder / f"{name}.png")
    (folder / "sim_s.txt").write_text(str(sim.d.time), encoding="utf-8")
    with (folder.parent / "stream.bin").open("ab") as stream:
        new_frames = sim.frames[getattr(sim, "published", 0) :]
        stream.write(np.asarray(new_frames, dtype="<f4").tobytes())
        sim.published = len(sim.frames)


def score(sim: Any) -> dict[str, Any]:
    delta = sim.d.body("red").xpos - sim.d.body("blue").xpos
    stacked = bool(
        "blue" in sim.contacts["red"]
        and "table" in sim.contacts["blue"]
        and delta[2] > 0.035
        and not any("claw" in g for g in sim.contacts["red"])
    )
    return {"stacked": stacked, "offset_mm": (delta * 1000.0).tolist()}


def finish(sim: Any, folder: Path) -> None:
    folder.mkdir(exist_ok=True, parents=True)
    np.save(folder / "final.npy", np.array(sim.frames))
    (folder / "final.npy").replace(folder / "qpos.npy")
    (folder / "stream.bin").unlink(missing_ok=True)
    sim.close()
