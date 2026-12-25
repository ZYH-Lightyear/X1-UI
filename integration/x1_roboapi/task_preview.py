"""Capture official policy chunks and prepare native requests without execution.

This entry point has no path to a native write. It keeps calibration identity
unchanged and leaves every movement/lifecycle request pending operator review.
"""

import argparse
import json
import time
import uuid
from pathlib import Path

from backend import NotReady
from server import make_server
from task_plan import CalibratedBackend, HERE, ROOT, build_preview as build_preview


class TaskPreviewBackend(CalibratedBackend):
    def info(self):
        d = super().info()
        d.update(mode="task-preview", motion_enabled=False, calibration_profile_verified=True)
        return d

    def prepare_actions(self, body):
        d = self.current()
        i = d["robot_info"]
        s = d["status"]
        if not self.is_started(d) or i["controller_running"] or s["actions"]:
            raise NotReady("Robot unavailable or moving")
        preview = self.build_chunk(body, d)
        preview.update(
            server_boot_id=d["server_boot_id"],
            calibration_id=self.calibration_id,
            created_at=time.time(),
            official_action_arrays=body,
            robot_info=i,
        )
        name = "chunk-" + uuid.uuid4().hex[:12] + ".json"
        dest = self.log_dir / name
        dest.write_text(json.dumps(preview, indent=2))
        (self.log_dir / "latest.json").write_text(json.dumps({"path": str(dest), "rows": preview["rows"]}))
        return {"preview_path": str(dest)}

    def execute(self, prepared, stopping=False):
        self.log(
            {"event": "task_preview_saved", "path": prepared["preview_path"], "native_write_sent": False}
        )
        return {
            "status": "interrupted",
            "executed_steps": 0,
            "error": "Task preview saved; no robot movement sent. Awaiting first task-motion review.",
        }

    def prepare_lifecycle(self, op):
        if op == "stop":
            return {}
        raise NotReady("Task preview mode: Start/Home motion is not executed")

    def stop(self):
        return {"status": "stopped", "scope": "preview_only", "robot_movement_sent": False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18766)
    p.add_argument("--log-dir", type=Path, default=ROOT / "work/roboapi-task-handoff")
    p.add_argument("--profile", type=Path, default=HERE / "runtime/console/dual-calibration.json")
    a = p.parse_args()
    b = TaskPreviewBackend(json.loads((HERE / "config.json").read_text()), a.log_dir, a.profile)
    b.start_feeds()
    s = make_server(b, a.port, allow_motion=True)
    print("Task preview only: policy actions captured; no native motion dispatched.", flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        s.server_close()
        b.close()


if __name__ == "__main__":
    main()
