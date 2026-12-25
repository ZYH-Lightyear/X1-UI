"""Verify MuJoCo camera alignment, depth frustum, letterbox export, and KSystem offline IK."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from apps.sim_mujoco.paths import (
    depth_intrinsics_vector,
    resolve_sim_paths,
    resolve_sim_profile,
)
from apps.sim_mujoco.planning import recorded_dispatch
from apps.sim_mujoco.scene import FLIP
from apps.sim_mujoco.world import X1Sim
from x1_core.backend.observation import export_letterbox_observation
from x1_core.kinematics.transforms import make_transform


def verify_camera() -> None:
    import mujoco as mj

    profile = resolve_sim_profile()
    paths = resolve_sim_paths(profile=profile)
    cal = profile.load_camera_calibration()
    depth_cal = profile.load_depth_calibration()
    depth_intr = depth_intrinsics_vector(depth_cal)
    world_from_base = profile.table.world_from_base()
    table_z = float(profile.table.table_z_m or 0.76)

    assert cal["extrinsics"] == json.loads(
        (paths.offline_dir / "extrinsics.json").read_text(encoding="utf-8")
    )
    for file in paths.archived_run_dir.glob("*/head.npz"):
        with np.load(file, allow_pickle=False) as packet:
            assert packet["mm"].shape[::-1] == tuple(depth_cal["size_wh"])
            np.testing.assert_array_equal(packet["intrinsics"], depth_intr)

    real_file = paths.archived_run_dir / "rgb" / "observation.json"
    real = json.loads(
        (real_file if real_file.exists() else paths.alignment_path).read_text(
            encoding="utf-8"
        )
    )
    sim = X1Sim(profile=profile)
    try:
        sim.refresh()
        with TemporaryDirectory() as dest:
            export_letterbox_observation(Path(dest), "probe", sim, profile=profile)
            obs = json.loads(
                (Path(dest) / "observation.json").read_text(encoding="utf-8")
            )
            assert obs["head_depth"]["rect"] == real["head_depth"]["rect"]
        for name, cam_model in sim.cams.items():
            np.testing.assert_allclose(
                obs["cameras"][name]["K"],
                real["cameras"][name]["K"],
                atol=1e-8,
                rtol=0,
            )
            assert sim.raw[name].shape == (720, 1280, 3) and sim.images[
                name
            ].size == (448, 252)
            mj_cam = sim.d.camera(name)
            np.testing.assert_allclose(
                cam_model.world_T_camera,
                world_from_base
                @ make_transform(mj_cam.xmat.reshape(3, 3) @ FLIP, mj_cam.xpos),
                atol=1e-9,
            )
        housing = sim.m.geom("b_link1").id
        for name in [*sim.cams, "head_depth"]:
            is_depth = name == "head_depth"
            w, h = depth_cal["size_wh"] if is_depth else cal["source_wh"]
            renderer = sim.renderers[(int(w), int(h))]
            sim.render(name, is_depth)
            visible = {
                g.objid
                for g in renderer.scene.geoms[: renderer.scene.ngeom]
                if g.objtype == mj.mjtObj.mjOBJ_GEOM
            }
            expected = set(range(sim.m.ngeom))
            if name in ("head", "head_depth"):
                expected.remove(housing)
            assert visible == expected, (name, visible ^ expected)
            c = renderer.scene.camera[0]
            fx = w * c.frustum_near / (2 * c.frustum_width)
            fy = h * c.frustum_near / (c.frustum_top - c.frustum_bottom)
            k = [
                fx,
                fy,
                (w - 1) / 2 - fx * c.frustum_center / c.frustum_near,
                fy * c.frustum_top / c.frustum_near - 0.5,
            ]
            ref = (
                list(depth_intr)
                if is_depth
                else [cal["intrinsics"][name][x] for x in ("fx", "fy", "cx", "cy")]
            )
            np.testing.assert_allclose(k, ref, rtol=0, atol=0.0001)
            print(name, "frustum max delta px", np.max(np.abs(np.subtract(k, ref))))
        assert sim.depth["mm"].shape == (352, 640)
        fx, fy, cx, cy = depth_intr
        T = sim.cams["head"].world_T_camera
        y, x = np.mgrid[0:120, 48:180]
        z = sim.depth["mm"][y, x] * 0.001
        factor = T[2, 0] * (x - cx) / fx + T[2, 1] * (y - cy) / fy + T[2, 2]
        unrounded = sim.render("head", True)[y, x]
        optical_err = np.abs(T[2, 3] + unrounded * factor - table_z) * 1000.0
        print("table before rounding max mm", optical_err.max())
        assert optical_err.max() < 0.01
        height = T[2, 3] + z * factor
        err = np.abs(height - table_z) * 1000.0
        print("table |delta Z| median/max mm", np.median(err), err.max())
        assert err.max() < 0.55
    finally:
        sim.close()


def verify_ik() -> None:
    profile = resolve_sim_profile()
    paths = resolve_sim_paths(profile=profile)
    plan_script = paths.package_dir / (
        "arm_plan.sh" if os.getenv("X1_SIM_QEMU") == "1" else "plan.sh"
    )
    plan_env = dict(os.environ, X1_SIM_DATA_DIR=str(paths.data_root))
    for number in range(151, 160):
        sim = X1Sim(number, profile=profile)
        try:
            _, cmd, pkt = recorded_dispatch(number, profile=profile)
            args = (cmd["arm"], cmd["xyz"], *cmd["angles"], cmd["grip"])
            req = sim.request(*args)
            assert req["snapshot"] == sim.template["snapshot"]
            assert sim.packet is not None
            for key in ("q_ref", "target_xyz", "target_quat"):
                np.testing.assert_allclose(
                    sim.packet[key], pkt[key], atol=1e-11, rtol=0
                )
            for key, val in sim.template["task"].items():
                if key == "fast_planning":
                    continue
                if key == "waypoints":
                    for field, vec in val[0]["arms"][0]["pose_in_base"].items():
                        np.testing.assert_allclose(
                            req["task"][key][0]["arms"][0]["pose_in_base"][field],
                            vec,
                            atol=1e-11,
                            rtol=0,
                        )
                elif key == "grasp_contact_box_m":
                    np.testing.assert_allclose(
                        req["task"][key], val, atol=1e-11, rtol=0
                    )
                else:
                    assert req["task"][key] == val, key
            for yaw in (0, 180):
                current = sim.request(
                    args[0], args[1], args[2], yaw, args[4], args[5]
                )
                result = json.loads(
                    subprocess.check_output(
                        [str(plan_script)],
                        input=json.dumps(current),
                        env=plan_env,
                        text=True,
                    )
                )
                print(
                    number, yaw, result["report"].splitlines()[0], flush=True
                )
                if yaw == 0:
                    assert (
                        "category=target_unreachable" in result["report"]
                        and "stage=endpoint_ik" in result["report"]
                    )
                else:
                    assert "q" in result
                    np.testing.assert_allclose(
                        result["q"][:7], current["snapshot"]["arms"][0]["position"]
                    )
        finally:
            sim.close()


if __name__ == "__main__":
    verify_camera()
    verify_ik()
