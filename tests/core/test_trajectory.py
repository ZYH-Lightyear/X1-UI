"""Lean, high-signal unit tests for ``x1_core.trajectory`` and ``ora_frames.json``."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import unittest

import jsonschema
import numpy as np

from x1_core.kinematics.transforms import FrameMapper, pose_to_matrix
from x1_core.profile import GripperCommandPolicy, load_ksystem_schema, load_profile, resolve_configs_root
from x1_core.trajectory import (
    DualTrajectoryPlanner,
    apply_lookahead_timing,
    build_dual_trajectory_preview,
    compute_calibration_id,
    compute_lookahead_timings,
)


FIXTURE_STATUS_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "robot_106_final_status.json"


def _load_robot_info() -> dict:
    return json.loads(FIXTURE_STATUS_PATH.read_text(encoding="utf-8"))["robot_info"]


def _make_stationary_actions(profile, robot_info: dict, rows: int = 4) -> dict:
    body: dict[str, list[list[float]]] = {}
    for arm_id, side in enumerate(("left", "right")):
        pose9 = FrameMapper(profile.arms[side]).observe(robot_info["arms"][arm_id]["ee_xquat_in_base"])
        body[f"{side}_arm"] = [list(pose9) for _ in range(rows)]
        body[f"{side}_gripper"] = [[0.25] for _ in range(rows)]
    return body


class TrajectoryCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = load_profile("x1_106_v2")
        self.robot_info = _load_robot_info()
        self.params_schema = load_ksystem_schema()["methods"]["execute_manipulation"]["params"]

    def test_lookahead_timings_first_frame_five_steps_and_speed_scaling(self) -> None:
        t1 = compute_lookahead_timings(5, speed=1.0, base_hz=30.0, linear_mps=0.02, angular_rad_s=0.15)
        np.testing.assert_allclose(t1["segment_durations_s"], [5.0 / 30.0] + [1.0 / 30.0] * 4)
        self.assertAlmostEqual(t1["linear_velocity_mps"], 0.02)
        self.assertAlmostEqual(t1["angular_velocity_rad_s"], 0.15)

        t_half = compute_lookahead_timings(5, speed=0.5, base_hz=30.0, linear_mps=0.02, angular_rad_s=0.15)
        np.testing.assert_allclose(t_half["segment_durations_s"], [5.0 / 15.0] + [1.0 / 15.0] * 4)
        self.assertAlmostEqual(t_half["linear_velocity_mps"], 0.01)
        self.assertAlmostEqual(t_half["angular_velocity_rad_s"], 0.075)

        for bad_speed in (0.0, 0.24, 1.01, float("nan"), True):
            with self.assertRaises(ValueError):
                compute_lookahead_timings(5, speed=bad_speed)  # type: ignore[arg-type]

    def test_apply_lookahead_timing_matches_ksystem_schema(self) -> None:
        body = _make_stationary_actions(self.profile, self.robot_info, rows=5)
        planner = DualTrajectoryPlanner(self.profile)
        chunk = planner.build_chunk(body, self.robot_info)
        apply_lookahead_timing(chunk, self.profile, speed=0.5)
        jsonschema.validate(chunk["native_request"], self.params_schema)
        req = chunk["native_request"]["DualFollowXquatTrajectoryReq"]
        self.assertAlmostEqual(req["segment_durations_s"][0], 5.0 / 15.0)
        self.assertAlmostEqual(req["linear_velocity_mps"], 0.01)

    def test_calibration_id_is_deterministic_and_sensitive_to_geometry(self) -> None:
        cal_id = compute_calibration_id(self.profile)
        self.assertTrue(cal_id.startswith(self.profile.machine_id + "-"))
        self.assertEqual(len(cal_id.rsplit("-", 1)[-1]), 16)

        modified_left = replace(
            self.profile.arms["left"],
            flange_to_ee_xyzw=(0.185, *self.profile.arms["left"].flange_to_ee_xyzw[1:]),
        )
        modified_profile = replace(
            self.profile,
            arms={"left": modified_left, "right": self.profile.arms["right"]},
        )
        self.assertNotEqual(cal_id, compute_calibration_id(modified_profile))

    def test_build_preview_binary_close_biased_and_continuous_modes(self) -> None:
        body = _make_stationary_actions(self.profile, self.robot_info, rows=6)
        openings = [0.12, 0.27, 0.40, 0.55, 0.90, 0.99]
        for side in ("left", "right"):
            body[f"{side}_gripper"] = [[v] for v in openings]

        preview = build_dual_trajectory_preview(body, self.profile, self.robot_info)
        jsonschema.validate(preview["native_request"], self.params_schema)
        req = preview["native_request"]["DualFollowXquatTrajectoryReq"]
        self.assertEqual(req["gpos_0"], [0.0, 0.0, 0.0, 0.0, 100.0, 100.0])
        self.assertEqual(req["gpos_1"], [0.0, 0.0, 0.0, 0.0, 100.0, 100.0])
        self.assertEqual(req["position_frame"], "arm_base_link")
        self.assertEqual(req["ik_domain"], "arm_only")

        cont_profile = replace(
            self.profile,
            gripper_command_policy=GripperCommandPolicy(mode="continuous", open_threshold=0.9),
        )
        cont_preview = build_dual_trajectory_preview(body, cont_profile, self.robot_info)
        jsonschema.validate(cont_preview["native_request"], self.params_schema)
        cont_req = cont_preview["native_request"]["DualFollowXquatTrajectoryReq"]
        np.testing.assert_allclose(cont_req["gpos_0"], [v * 100.0 for v in openings])

    def test_promoted_ora_frames_config_validates(self) -> None:
        path = resolve_configs_root() / "calibrations" / "ora_frames.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(pose_to_matrix(data["world_from_base"]).shape, (4, 4))
        for side in ("left", "right"):
            mat = pose_to_matrix(data["ee_from_grasp"][side])
            self.assertAlmostEqual(float(np.linalg.det(mat[:3, :3])), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
