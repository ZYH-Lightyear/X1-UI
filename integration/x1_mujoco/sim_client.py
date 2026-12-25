"""Process transport only. A policy can use this with no MuJoCo or RUA imports."""

import json
import os
import subprocess
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


class Simulator:
    def __init__(self, run, instruction, start_action=None):
        self.run = Path(run).resolve()
        self.run.mkdir(parents=True, exist_ok=False)
        python = os.environ.get("X1_SIM_PYTHON", sys.executable)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        self.worker = subprocess.Popen(
            [python, "-u", str(HERE / "sim_worker.py"), str(self.run)],
            env=env,
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.time = 0.0
        try:
            self.call(instruction=instruction, start_action=start_action)
        except BaseException:
            self.close()
            raise

    def call(self, **command):
        print(json.dumps(command, allow_nan=False), file=self.worker.stdin, flush=True)
        line = self.worker.stdout.readline()
        if not line:
            raise RuntimeError(f"sim_worker exited ({self.worker.wait()})")
        data = json.loads(line)
        self.time = data["sim_s"]
        if "frame" in data:
            self.frame = self.run / data["frame"]
        return data

    def close(self):
        self.worker.stdin.close()
        self.worker.stdout.close()
        self.worker.wait()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
