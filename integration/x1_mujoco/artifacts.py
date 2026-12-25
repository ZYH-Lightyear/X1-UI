"""Per-episode frame files for local and H20 viewers."""

import json
import numpy as np
from PIL import Image
from x1_observation import export
from cameras import CAL, WORLD_FROM_BASE


def snapshot(sim, folder, task):
    sim.refresh()
    export(folder, task, sim)
    raw = folder / "raw"
    raw.mkdir(exist_ok=True)
    for name, rgb in sim.raw.items():
        Image.fromarray(rgb).save(raw / (name + ".png"), compress_level=1)
    (raw / "sensors.json").write_text(
        json.dumps(
            dict(
                **sim.obs,
                rgb_wh=CAL["source_wh"],
                intrinsics=CAL["intrinsics"],
                base_T_camera={
                    name: (WORLD_FROM_BASE.T @ cam.world_T_camera).tolist()
                    for name, cam in sim.cams.items()
                },
                depth_frame="head",
                depth_units="mm",
                sim_s=sim.d.time,
                depth_intrinsics=sim.depth["intrinsics"].tolist(),
                depth_wh=sim.depth["mm"].shape[::-1],
                start_action=sim.start_action,
            )
        )
    )
    for name in ("overview", "detail"):
        Image.fromarray(sim.render(name)).save(folder / (name + ".png"))
    (folder / "sim_s.txt").write_text(str(sim.d.time))
    # Publish completed snapshots without waiting for a viewer.
    with (folder.parent / "stream.bin").open("ab") as stream:
        new_frames = sim.frames[getattr(sim, "published", 0) :]
        stream.write(np.asarray(new_frames, dtype="<f4").tobytes())
        sim.published = len(sim.frames)


def score(sim):
    delta = sim.d.body("red").xpos - sim.d.body("blue").xpos
    stacked = bool(
        "blue" in sim.contacts["red"]
        and "table" in sim.contacts["blue"]
        and delta[2] > 0.035
        and not any("claw" in g for g in sim.contacts["red"])
    )
    return dict(stacked=stacked, offset_mm=(delta * 1000).tolist())


def finish(sim, folder):
    folder.mkdir(exist_ok=True, parents=True)
    np.save(folder / "final.npy", np.array(sim.frames))
    (folder / "final.npy").replace(folder / "qpos.npy")
    (folder / "stream.bin").unlink(missing_ok=True)
    sim.close()
