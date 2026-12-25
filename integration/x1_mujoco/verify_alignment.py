"""Check simulation against archived observations and the offline KSystem library only."""

import json
import os
import subprocess
import mujoco as mj
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np

from world import X1Sim
from scene import CAL, DEPTH, FLIP, OFFLINE, HERE
from planning import RUN, recorded_dispatch
from cameras import WORLD_FROM_BASE, transform
from x1_observation import export


def verify_camera():
    assert CAL["extrinsics"] == json.loads((OFFLINE / "extrinsics.json").read_text())
    for file in RUN.glob("*/head.npz"):
        with np.load(file) as packet:
            assert packet["mm"].shape[::-1] == tuple(DEPTH["size_wh"])
            np.testing.assert_array_equal(packet["intrinsics"], DEPTH["intrinsics"])
    real_file = RUN / "rgb/observation.json"
    real = json.loads(
        (real_file if real_file.exists() else HERE / "build/alignment.json").read_text()
    )
    sim = X1Sim()
    try:
        sim.refresh()
        with TemporaryDirectory() as dest:
            export(Path(dest), "probe", sim)
            obs = json.loads((Path(dest) / "observation.json").read_text())
            assert obs["head_depth"]["rect"] == real["head_depth"]["rect"]
        for name, c in sim.cams.items():
            np.testing.assert_allclose(
                obs["cameras"][name]["K"], real["cameras"][name]["K"], atol=1e-8, rtol=0
            )
            assert sim.raw[name].shape == (720, 1280, 3) and sim.images[name].size == (
                448,
                252,
            )
            cam = sim.d.camera(name)
            np.testing.assert_allclose(
                c.world_T_camera,
                WORLD_FROM_BASE @ transform(cam.xmat.reshape(3, 3) @ FLIP, cam.xpos),
                atol=1e-9,
            )
        housing = sim.m.geom("b_link1").id
        for name in [*sim.cams, "head_depth"]:
            depth = name == "head_depth"
            w, h = DEPTH["size_wh"] if depth else CAL["source_wh"]
            r = sim.renderers[w, h]
            sim.render(name, depth)
            visible = {
                g.objid
                for g in r.scene.geoms[: r.scene.ngeom]
                if g.objtype == mj.mjtObj.mjOBJ_GEOM
            }
            expected = set(range(sim.m.ngeom))
            if name in ("head", "head_depth"):
                expected.remove(housing)
            assert visible == expected, (name, visible ^ expected)
            c = r.scene.camera[0]
            fx = w * c.frustum_near / (2 * c.frustum_width)
            fy = h * c.frustum_near / (c.frustum_top - c.frustum_bottom)
            k = [
                fx,
                fy,
                (w - 1) / 2 - fx * c.frustum_center / c.frustum_near,
                fy * c.frustum_top / c.frustum_near - 0.5,
            ]
            ref = (
                DEPTH["intrinsics"]
                if depth
                else [CAL["intrinsics"][name][x] for x in ("fx", "fy", "cx", "cy")]
            )
            np.testing.assert_allclose(k, ref, rtol=0, atol=0.0001)
            print(name, "frustum max delta px", np.max(np.abs(np.subtract(k, ref))))
        assert sim.depth["mm"].shape == (352, 640)
        fx, fy, cx, cy = DEPTH["intrinsics"]
        T = sim.cams["head"].world_T_camera
        # Include the top strip previously occluded by b_link1. The ray
        # through this empty patch should reach the table in both passes.
        y, x = np.mgrid[0:120, 48:180]
        z = sim.depth["mm"][y, x] * 0.001
        factor = T[2, 0] * (x - cx) / fx + T[2, 1] * (y - cy) / fy + T[2, 2]
        unrounded = sim.render("head", True)[y, x]
        optical_err = np.abs(T[2, 3] + unrounded * factor - 0.76) * 1000
        print("table before rounding max mm", optical_err.max())
        assert optical_err.max() < 0.01
        height = T[2, 3] + z * factor
        err = np.abs(height - 0.76) * 1000
        print("table |delta Z| median/max mm", np.median(err), err.max())
        assert err.max() < 0.55
    finally:
        sim.close()


def verify_ik():
    for n in range(151, 160):
        sim = X1Sim(n)
        _, cmd, pkt = recorded_dispatch(n)
        args = (cmd["arm"], cmd["xyz"], *cmd["angles"], cmd["grip"])
        req = sim.request(*args)
        assert req["snapshot"] == sim.template["snapshot"]
        for k in ("q_ref", "target_xyz", "target_quat"):
            np.testing.assert_allclose(sim.packet[k], pkt[k], atol=1e-11, rtol=0)
        for k, v in sim.template["task"].items():
            if k == "fast_planning":
                continue
            if k == "waypoints":
                for field, vec in v[0]["arms"][0]["pose_in_base"].items():
                    np.testing.assert_allclose(
                        req["task"][k][0]["arms"][0]["pose_in_base"][field],
                        vec,
                        atol=1e-11,
                        rtol=0,
                    )
            elif k == "grasp_contact_box_m":
                np.testing.assert_allclose(req["task"][k], v, atol=1e-11, rtol=0)
            else:
                assert req["task"][k] == v, k
        for yaw in (0, 180):
            current = sim.request(args[0], args[1], args[2], yaw, args[4], args[5])
            result = json.loads(
                subprocess.check_output(
                    [
                        str(
                            HERE
                            / (
                                "arm_plan.sh"
                                if os.getenv("X1_SIM_QEMU") == "1"
                                else "plan.sh"
                            )
                        )
                    ],
                    input=json.dumps(current),
                    text=True,
                )
            )
            print(n, yaw, result["report"].splitlines()[0], flush=True)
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
        sim.close()


if __name__ == "__main__":
    verify_camera()
    verify_ik()
