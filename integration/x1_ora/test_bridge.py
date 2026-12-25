"""Offline tests using the actual Amazon streaming server and synthetic policy events."""
import asyncio
import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import bridge as b
from ora.inference.streaming import (StreamingInferenceServer, StreamingServerCfg, BackendActionResult,
                                    BackendRouteEvent, BackendTextDeltaEvent, Route)


def fake_rows():
    # Left arm advances by 1 cm total. Right arm stays open and stationary.
    rows = np.tile([0,0,0, 1,0,0, 0,1,0, 0] * 2, (5,1)).astype(np.float32)
    rows[:, 0] = np.arange(1, 6) * .002
    rows[-1, 9] = 1
    return rows


class Fixture:
    action_temperature_max = None
    supports_decode_options_override = True
    supports_chat_attachments = False

    async def open_session(self, context):
        self.frames = []
        return self

    async def infer(self, observation):
        self.frames.append(observation)
        if observation.observation_seq == 0:
            yield BackendRouteEvent(Route.TEXT, 0)
            yield BackendTextDeltaEvent((1,), "test")
        else:
            yield BackendRouteEvent(Route.ACTION, 1)
            yield BackendActionResult(tuple(range(1, 15)), fake_rows(), {})

    async def close(self):
        pass


class TestOra(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.info, self.raw, _ = b.load_sample(b.SAMPLE)
        self.frames = json.loads((b.HERE / "frames.json").read_text())
        self.anchor = b.Anchor(self.info, self.frames)

    async def test_official_server(self):
        cfg = StreamingServerCfg(checkpoint_sha256="synthetic", config_sha256="fixture",
            camera_keys=tuple(b.CAMERAS), camera_shapes=tuple(map(tuple,b.SHAPES)),
            action_horizon=5, action_dim=20, state_dim=20, replan_stride=5,
            action_start_offset_steps=5, action_space_id=b.SPACE, max_context_tokens=131072, port=0)
        backend = Fixture()
        async with StreamingInferenceServer(backend, cfg).serve() as server:
            url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
            response, rows = await asyncio.wait_for(
                b.predict(url, "fixture", b.model_images(self.raw), self.anchor.state), 8)
        self.assertEqual(response['observation_seq'], 1)
        self.assertEqual(len(backend.frames), 2)
        for obs in backend.frames:
            self.assertEqual([list(x.shape) for x in obs.images], b.SHAPES)
            np.testing.assert_array_equal(obs.state, self.anchor.state)
            self.assertAlmostEqual(obs.action_temperature, 0.6)
            self.assertAlmostEqual(obs.state[9], 1-self.info['arms'][0]['gripper_angle']/100)
        out = self.anchor.preview(rows)
        self.assertFalse(out['execution_enabled'])
        np.testing.assert_allclose(out['arms']['left']['delta_last_m'], [.01,0,0], atol=1e-8)
        np.testing.assert_allclose(out['arms']['right']['delta_last_m'], 0, atol=1e-8)
        req = out['native_request']['DualFollowXquatTrajectoryReq']
        self.assertEqual(req['gpos_0'], [100,100,100,100,0])
        self.assertEqual(req['gpos_1'], [100]*5)
        self.assertEqual(req['ik_domain'], 'arm_only')
        self.assertEqual(req['segment_durations_s'], [1/30]*5)

    def test_grasp_axes_both_arms(self):
        for j, arm in enumerate(self.info["arms"]):
            ee = b.matrix_from_pose7(arm["ee_xquat_in_base"])[:3, :3]
            expected = self.anchor.world[:3, :3] @ ee
            np.testing.assert_allclose(self.anchor.state[10*j+3:10*j+9],
                                       np.r_[-expected[:, 1], expected[:, 0]], atol=1e-7)
            np.testing.assert_allclose(self.anchor.poses[j][:3, 2], expected[:, 2], atol=1e-7)

    def test_world_rotation_and_nonzero_tcp(self):
        self.frames['world_from_base'] = [.3,.2,0,*Rotation.from_euler('z',90,degrees=True).as_quat()]
        self.frames['ee_from_grasp']['left'][2] = .045
        anchor = b.Anchor(self.info,self.frames)
        rows = fake_rows()
        rot = Rotation.from_euler('x',.2).as_matrix()
        rows[:,3:9] = rot[:,:2].T.flatten()
        out = anchor.preview(rows)
        last = b.matrix_from_pose7(out['arms']['left']['last_ee_base'])
        actual = anchor.world @ last @ anchor.tools[0]
        np.testing.assert_allclose(actual[:3,3], anchor.poses[0][:3,3]+[.01,0,0], atol=1e-8)
        np.testing.assert_allclose(actual[:3,:3], rot @ anchor.poses[0][:3,:3], atol=1e-7)

    def test_invalid_rot6d(self):
        rows = fake_rows()
        rows[0,6:9] = rows[0,3:6]
        with self.assertRaises(ValueError):
            self.anchor.preview(rows)


if __name__ == '__main__':
    unittest.main()
