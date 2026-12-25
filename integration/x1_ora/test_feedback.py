import json
from pathlib import Path
import tempfile
import unittest

from feedback import recent


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "execution.jsonl"

    def append(self, **row):
        with self.log.open("a") as f:
            f.write(json.dumps(dict(time_unix=123, **row)) + "\n")

    def test_reject_then_success(self):
        result = dict(status=1, code="target_unreachable", stage="terminal_validation",
                      terminal_reason="failed", execution_lineage_truncated=False, execution_ids=[],
                      resources=[], error="terminal rotation tolerance was not reached", planning=dict(
                          metrics=[dict(name="terminal_rotation_error_rad", value=0.5),
                                   dict(name="terminal_position_error_m", value=.0131)]))
        self.append(result=dict(result=result, action_id="14", server_boot_id="private"))
        self.append(event="not_executed", reason="target_unreachable")
        self.append(result=dict(action_id="15", result=dict(status=0, code="none", resources=[])))
        events = recent(self.log)["events"]
        self.assertEqual([e["action"] for e in events], ["15", "14"])
        self.assertNotIn("private", str(events))
        for text in ("姿态超差", "13.1 mm", "28.6°", "未执行"):
            self.assertIn(text, events[1]["message"])
        result.update(execution_ids=["1"], error="terminal position tolerance was not reached")
        self.append(result=dict(result=result))
        message = recent(self.log)["events"][0]["message"]
        self.assertIn("位置超差", message)
        self.assertNotIn("未执行", message)

    def test_read_during_append(self):
        self.assertTrue(recent(self.log)["unavailable"])
        self.log.write_bytes(b'bad line\n')
        self.append(event="not_executed", reason="observation_unavailable", detail="Stale camera ego")
        arm = dict(resource="left_arm", terminal_reason="best_effort_settled", status=0, position_error_m=.015)
        self.append(result=dict(result=dict(status=0, code="none", resources=[arm])))
        with self.log.open("a") as f:
            f.write('{"time_unix":')
        events = recent(self.log)["events"]
        self.assertEqual(len(events), 2)
        self.assertIn("左臂 15.0 mm", events[0]["message"])
        self.assertIn("Stale camera ego", events[1]["message"])
