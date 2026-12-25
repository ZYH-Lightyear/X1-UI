"""Workstation side of a single H20 Riemann-RUA episode."""

from __future__ import annotations

import base64
from collections.abc import Callable
import json
from pathlib import Path
import subprocess
from typing import Any

from x1_core.backend.rpc import OperatorStop, dispatch_step_rpc


dispatch = dispatch_step_rpc


def serve(
    host: str,
    cmd: str,
    robot: Any,
    live: bool,
    capture: Callable[[Any], tuple[str, Path]],
    seq: str,
    log: Callable[..., None],
) -> None:
    process = subprocess.Popen(
        ["ssh", "-T", "-o", "BatchMode=yes", host, cmd],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    previous = 0
    checked = False
    try:
        assert process.stdout is not None and process.stdin is not None
        for line in process.stdout:
            event = json.loads(line, parse_constant=lambda _: None)
            if "x1_rpc" in event:
                call = event["x1_rpc"]
                if call["id"] != previous + 1:
                    raise RuntimeError("Out-of-order X1 request")
                previous = call["id"]
                feedback = dispatch_step_rpc(robot, call, live, log)
                robot.refresh()
                robot.sync_state()
                seq, folder = capture(robot)
                obs = json.loads(
                    (folder / "observation.json").read_text(encoding="utf-8")
                )
                files = {
                    f: base64.b64encode((folder / f).read_bytes()).decode("ascii")
                    for f in [
                        "head_mm.npy",
                        *(f"{k}.png" for k in obs["cameras"]),
                    ]
                }
                msg = {
                    "id": previous,
                    "feedback": feedback,
                    "obs": obs,
                    "files": files,
                }
                process.stdin.write(json.dumps(msg, allow_nan=False) + "\n")
                process.stdin.flush()
                continue
            if "link" in event:
                link = event["link"]
                state = robot.state()
                checked = (
                    previous == link["seq"] == 1
                    and set(link["cameras"]) == set(robot.images)
                    and link["arms"]
                    == {
                        arm: [round(v, 4) for v in getattr(state, arm).at]
                        for arm in ("left", "right")
                    }
                )
                log(link=link, verified=checked)
                print("H20 -> X1 -> H20:", link, flush=True)
                continue
            if "inference_start" in event:
                event["sequence"] = seq
            if "tool" in event:
                print("Official tool:", event["tool"], flush=True)
            log(**event)
        if process.wait():
            raise RuntimeError("H20 session failed")
        if not live and not checked:
            raise RuntimeError("Missing read-only X1 acknowledgement")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.stdin is not None:
            process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()


__all__ = [
    "OperatorStop",
    "dispatch",
    "serve",
]
