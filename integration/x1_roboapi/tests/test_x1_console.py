"""Official SDK, simulated HTTP receipts and policy. No network or robot."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

import httpx
import numpy as np
from roboapi.calibration.robot_client import DualRobotClient
from roboapi.policy.protocol import DualActionChunk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from x1_console import X1DualRun


class ConsoleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        client = DualRobotClient("http://127.0.0.1:1")
        client.close()
        client._http = httpx.Client(base_url="http://127.0.0.1:1",transport=httpx.MockTransport(self.handle))
        self.addCleanup(client.close)
        self.runloop = r = X1DualRun(client, Mock(), model="mock", robot="yam", url="",
                                    token_configured=False, data_dir=Path(tmp.name),
                                    calibration=Mock(profile=Path(tmp.name) / "profile.json"))
        r.tasks.begin("test")
        r.chunk_range = (0, 2)
        r.policy = Mock()
        r._observation = Mock(side_effect=self.observe)
        r.policy.infer_dual.side_effect = self.infer
        self.sent, self.stops = [], 0
        self.stop_code = 200
        self.rounds = 0
        self.rotations = np.stack([np.eye(3)]*2)

    def observe(self):
        self.rounds += 1
        poses = np.array([[self.rounds,0.,0.,1.,0.,0.,0.]]*2)
        return np.zeros(20), poses, (None,)*3

    def infer(self, **kw):
        return DualActionChunk(np.stack([kw["left_pose7"]]*2), np.ones(2),
                               np.stack([kw["right_pose7"]]*2), np.ones(2), 30, 1, "test",
                               request_id=f"req-{self.rounds}")

    def handle(self, req):
        if req.url.path == "/v1/info":
            return httpx.Response(200,json={"control_state":"started"})
        if req.url.path == "/v1/stop":
            self.stops += 1
            return httpx.Response(self.stop_code, json={"status":"stopped" if self.stop_code == 200 else "pending"})
        self.assertEqual(req.url.path, "/v1/actions")
        self.sent.append(json.loads(req.content)["left_arm"][0][0])
        if len(self.sent) == len(self.replies) and self.stop_on_last:
            self.runloop._abort.set()
        return httpx.Response(200, json=self.replies[len(self.sent)-1])

    def test_zero_steps_reobserve_same_session(self):
        self.stop_on_last = True
        self.replies = [dict(status="interrupted",executed_steps=0,reason=why)
                        for why in ("target_unreachable","stability_violation")]
        self.replies.append(dict(status="completed",executed_steps=2))
        r = self.runloop
        r._run(self.rotations)
        self.assertEqual(self.sent,[1,2,3])
        self.assertEqual(self.stops,0)
        self.assertEqual(r._executed_steps,2)
        r.policy.begin_session.assert_called_once()
        self.assertEqual([(c.args[1],c.kwargs["completed"]) for c in r.policy.record_execution.call_args_list],
                         [(0,False),(0,False),(2,True)])
        path = r.tasks.root / r.tasks.current()["id"] / "skipped.jsonl"
        self.assertEqual([json.loads(x)["request_id"] for x in path.read_text().splitlines()],["req-1","req-2"])

    def test_operator_stop_wins(self):
        self.stop_on_last = True
        self.replies = [dict(status="interrupted",executed_steps=0,reason="target_unreachable")]
        self.runloop._run(self.rotations)
        self.assertEqual(self.sent,[1])
        self.assertEqual(self.runloop._skipped,0)

    def test_partial_is_not_a_skip(self):
        self.stop_on_last = False
        self.replies = [dict(status="interrupted",executed_steps=1,reason="target_unreachable")]
        self.runloop._run(self.rotations)
        self.assertEqual(self.sent,[1])
        self.assertEqual(self.runloop._skipped,0)
        self.assertEqual(self.runloop._executed_steps,1)

    def test_force_is_not_a_planning_rejection(self):
        self.stop_on_last = False
        self.replies = [dict(status="interrupted",error="left_arm / force_threshold_reached")]
        self.runloop._run(self.rotations)
        self.assertEqual(self.stops,1)
        self.assertEqual(self.sent,[1])
        self.assertEqual(self.runloop._skipped,0)
        self.runloop.policy.record_execution.assert_not_called()

    def test_settled_force_reobserves_and_dispatches_new_block(self):
        self.stop_on_last = True
        self.replies = [
            dict(status="completed", executed_steps=2),
            dict(status="interrupted", completion_policy="force_stop_settled",
                 error="left_arm / force_threshold_reached"),
            dict(status="completed", executed_steps=2),
        ]
        r = self.runloop
        r._mode = "running"
        r._run(self.rotations)
        self.assertEqual(self.sent, [1, 2, 3])
        self.assertEqual(self.stops, 1)
        self.assertEqual(r.policy.begin_session.call_count, 2)
        self.assertEqual(r.policy.infer_dual.call_count, 3)
        self.assertEqual([(c.args[0].request_id, c.args[1], c.kwargs["completed"])
                          for c in r.policy.record_execution.call_args_list],
                         [("req-1", 2, True), ("req-3", 2, True)])
        self.assertEqual(r._executed_steps, 4)
        self.assertEqual(r._contacts, 1)
        self.assertEqual(r.tasks.current()["runs"], 1)
        self.assertEqual(r.tasks.current()["stop_reason"], "stopped")
        root = r.tasks.root / r.tasks.current()["id"]
        contact = json.loads((root / "contacts.jsonl").read_text())
        self.assertIsNone(contact["executed_steps"])
        self.assertEqual(contact["request_id"], "req-2")
        self.assertFalse((root / "predictions.jsonl").exists())

    def test_unconfirmed_force_stop_never_restarts_session(self):
        self.stop_on_last = False
        self.stop_code = 503
        self.replies = [dict(status="interrupted", completion_policy="force_stop_settled",
                             error="right_arm / force_threshold_reached")]
        r = self.runloop
        r._run(self.rotations)
        self.assertEqual(self.sent, [1])
        self.assertEqual(self.stops, 1)
        r.policy.begin_session.assert_called_once()
        r.policy.record_execution.assert_not_called()
        self.assertIn("503", r._error)

    def test_stop_during_force_recovery_prevents_next_session(self):
        self.stop_on_last = False
        self.replies = [dict(status="interrupted", completion_policy="force_stop_settled",
                             error="right_arm / force_threshold_reached")]
        r = self.runloop
        r.policy.end_session.side_effect = lambda reason: r._abort.set()
        r._run(self.rotations)
        self.assertEqual(self.sent, [1])
        self.assertEqual(r._contacts, 1)
        r.policy.begin_session.assert_called_once()
        self.assertEqual(r.policy.infer_dual.call_count, 1)

    def test_external_replacement_then_new_run(self):
        from unittest.mock import patch
        from test_adapter import snapshot
        from roboapi.dual_run import DualRun
        r = self.runloop
        self.stop_on_last = False
        self.replies = [
            dict(status="interrupted", reason="native_cancelled", action_id="215",
                 server_boot_id="boot", error="Cancelled during execution; partial row count unknown"),
            dict(status="completed", executed_steps=2),
        ]
        data = snapshot()
        data.update(server_boot_id="boot", adapter=dict(unknown_motion_outcome=False,
                    motion_active=False, stop_pending=False, stop_error="not confirmed"))
        def respond(req):
            if req.url.path == "/v1/diagnostics":
                return httpx.Response(200, json={k:data[k] for k in ("server_boot_id","status","robot_info","adapter")})
            if req.url.path == "/v1/stop" and self.stops == 0:
                self.stops += 1
                return httpx.Response(503,json={"stop_confirmed":False})
            return self.handle(req)
        r.device._http.close()
        r.device._http = httpx.Client(base_url="http://127.0.0.1:1",transport=httpx.MockTransport(respond),
                                      event_hooks={"response":[r._capture]})
        r._run(self.rotations)
        self.assertEqual(r.tasks.current()["stop_reason"], "cancelled")
        self.assertIsNotNone(r.device._motion)
        r.policy.record_execution.assert_not_called()
        with patch.object(DualRun, 'start') as start:
            data['status'].update(actions=[dict(id="216")], total_actions=1)
            with self.assertRaises(RuntimeError):
                r.start("new")
            data['status'].update(actions=[],total_actions=0)
            with patch.dict(data,server_boot_id='rebooted'), self.assertRaises(RuntimeError):
                r.start("new")
            with patch.dict(data['adapter'],unknown_motion_outcome=True), self.assertRaises(RuntimeError):
                r.start("new")
            start.assert_not_called()
            self.assertEqual(self.stops,1)
            r.start("new")
            start.assert_called_once()
        self.assertIsNone(r.device._motion)
        self.stop_on_last = True
        r.tasks.begin("new")
        r._run(self.rotations)
        self.assertEqual(self.sent,[1,2])
        self.assertEqual(self.stops,2)
        self.assertEqual(r._executed_steps,2)
