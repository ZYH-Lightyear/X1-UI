"""Verify actual SDK image payloads locally, without a robot or cloud session."""
import base64
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from roboapi.policy import OpenAIChatPolicyClient
from roboapi.policy.protocol import encode_dual_observation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from x1_console import X1PolicyClient


class PolicyImageTests(unittest.TestCase):
    def test_three_center_crops_at_sdk_boundary(self):
        client = X1PolicyClient("https://api.pokebot.com/v1", robot="yam", image_height=None)
        source = np.random.default_rng(7).integers(256, size=(3, 360, 640, 3), dtype=np.uint8)
        original = source.copy()
        pose = np.array([0., 0., 1., 1., 0., 0., 0.])
        with patch.object(OpenAIChatPolicyClient, "infer_dual") as infer:
            infer.return_value.warnings = ()
            client.infer_dual(head=source[0], left_wrist=source[1], right_wrist=source[2],
                              left_pose7=pose, right_pose7=pose, left_gripper=1., right_gripper=0.,
                              instruction="test")
        args = infer.call_args.kwargs.copy()
        images = tuple(args.pop(name) for name in ("head", "left_wrist", "right_wrist"))
        body = encode_dual_observation(images=images, image_height=client._image_height, **args)
        self.assertEqual(len(body["content"]), 4)
        for frame, item in zip(original, body["content"][1:]):
            data = base64.b64decode(item["image_url"]["url"].split(",")[1])
            actual = Image.open(io.BytesIO(data))
            expected = Image.fromarray(frame[:, 80:560]).resize((640, 480), Image.Resampling.LANCZOS)
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
        np.testing.assert_array_equal(original, source)
