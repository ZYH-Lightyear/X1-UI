"""Subprocess transport client for ``apps.sim_mujoco.sim_worker`` (zero MuJoCo imports)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]


class Simulator:
    def __init__(
        self,
        run: str | Path,
        instruction: str,
        start_action: int | None = None,
    ) -> None:
        self.run = Path(run).resolve()
        self.run.mkdir(parents=True, exist_ok=False)
        python = os.environ.get("X1_SIM_PYTHON", sys.executable)
        env = os.environ.copy()
        existing_py = env.get("PYTHONPATH", "")
        src_paths = [str(REPO_ROOT), str(REPO_ROOT / "src")]
        if existing_py:
            src_paths.append(existing_py)
        env["PYTHONPATH"] = os.pathsep.join(src_paths)
        self.worker = subprocess.Popen(
            [python, "-B", "-u", str(HERE / "sim_worker.py"), str(self.run)],
            env=env,
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.time = 0.0
        self.frame: Path = self.run / "initial"
        try:
            self.call(instruction=instruction, start_action=start_action)
        except BaseException:
            self.close()
            raise

    def call(self, **command: Any) -> dict[str, Any]:
        assert self.worker.stdin is not None and self.worker.stdout is not None
        print(json.dumps(command, allow_nan=False), file=self.worker.stdin, flush=True)
        line = self.worker.stdout.readline()
        if not line:
            raise RuntimeError(f"sim_worker exited ({self.worker.wait()})")
        data = json.loads(line)
        self.time = float(data["sim_s"])
        if "frame" in data:
            self.frame = self.run / data["frame"]
        return data

    def close(self) -> None:
        if self.worker.stdin is not None:
            self.worker.stdin.close()
        if self.worker.stdout is not None:
            self.worker.stdout.close()
        self.worker.wait()

    def __enter__(self) -> Simulator:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
