"""Standalone stdio MuJoCo session runner for local ``check`` and H20 episodes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import select
import signal
import sys
import threading
from types import SimpleNamespace
from typing import Any

from apps.sim_mujoco.request_images import collect, watch_upstream_results
from apps.sim_mujoco.rua_adapter import _load_upstream_runtime, build_sim_session


_output_lock = threading.Lock()


def emit(event: dict[str, Any]) -> None:
    with _output_lock:
        print(json.dumps(event), file=sys.__stdout__, flush=True)


def main() -> None:
    folder = Path(__file__).resolve().parent
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    sys.stdout = sys.stderr

    if sys.platform.startswith("linux"):

        def monitor_stdin() -> None:
            poll = select.poll()
            poll.register(sys.stdin, select.POLLHUP | select.POLLERR)
            poll.poll()
            os.kill(os.getpid(), signal.SIGINT)

        threading.Thread(target=monitor_stdin, daemon=True).start()

    rt = _load_upstream_runtime()
    session = build_sim_session(folder, lambda **_: None)

    if mode != "model":
        from riemann_rua.core.runtime.kernel import Kernel

        session.open(
            None,
            SimpleNamespace(event=lambda *a: None, state=lambda *a: None),
            lambda *a: None,
        )
        kernel = Kernel(folder / "check", session.dispatch)
        try:
            result = kernel.run((folder / "stack.kernel").read_text(encoding="utf-8"))
            emit({"kernel": str(result.output)[:600], "error": str(result.error)})
            if result.error or result.stopped:
                raise RuntimeError(result.error or "Session ended")
        finally:
            kernel.close()
        return

    import yaml
    from riemann_rua.harness.config import HarnessSettings
    from riemann_rua.harness.episode import HarnessEpisode

    sent: set[str] = set()
    done = threading.Event()

    def emit_with_images(event: dict[str, Any]) -> None:
        emit(event)
        if "inference_start" in event:
            turn = event["inference_start"]
            path = next(
                folder.glob(f"results/*/model/attempt-{turn:06d}/request.raw.json"),
                None,
            )
            if path is not None:
                try:
                    emit({"model_images": collect(path, sent)})
                except (ValueError, OSError, KeyError) as error:
                    emit({"image_error": str(error)})

    watcher = threading.Thread(
        target=watch_upstream_results, args=(folder, done, emit_with_images)
    )
    watcher.start()
    try:
        config = yaml.safe_load(
            Path("policy/Riemann-RUA/deploy.yml").read_text(encoding="utf-8")
        )
        episode = HarnessEpisode(
            session,
            HarnessSettings.from_config(config),
            folder / "results",
            model_config=config,
        )
        episode.run()
    finally:
        done.set()
        watcher.join()
    result_data = json.loads(
        (episode.rec.dir / "result.json").read_text(encoding="utf-8")
    )
    if result_data.get("finish"):
        emit({"finish": result_data["finish"]})
    if episode.errors:
        raise RuntimeError(episode.errors)
    _ = rt


if __name__ == "__main__":
    main()
