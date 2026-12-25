"""H20 entrypoint. Run inside runs/x1/<simulation>/, with the existing RUA adapter."""

from pathlib import Path
import sys
from types import SimpleNamespace

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parent))
import x1_live  # noqa: E402
from riemann_rua.core.runtime.kernel import Kernel  # noqa: E402


class Simulation(x1_live.LiveSession):
    def timing_note(self):
        return super().timing_note().replace("Live X1.", "MuJoCo X1.")


if __name__ == "__main__":
    sys.stdout = sys.stderr
    # Stop this episode if its SSH pipe closes while inference is in flight.
    if sys.platform.startswith("linux"):
        import os
        import select
        import signal
        import threading

        def monitor():
            poll = select.poll()
            poll.register(sys.stdin, select.POLLHUP | select.POLLERR)
            poll.poll()
            os.kill(os.getpid(), signal.SIGINT)

        threading.Thread(target=monitor, daemon=True).start()
    if sys.argv[1] != "model":
        session = Simulation(folder)
        session.open(
            None,
            SimpleNamespace(event=lambda *a: None, state=lambda *a: None),
            lambda *a: None,
        )
        kernel = Kernel(folder / "check", session.dispatch)
        try:
            result = kernel.run((folder / "stack.kernel").read_text())
            x1_live.emit(dict(kernel=str(result.output)[:600], error=str(result.error)))
            if result.error or result.stopped:
                raise RuntimeError(result.error or "Session ended")
        finally:
            kernel.close()
    else:
        from request_images import collect

        sent = set()
        emit = x1_live.emit

        def with_images(event):
            emit(event)
            if "inference_start" in event:
                turn = event["inference_start"]
                path = next(
                    folder.glob(f"results/*/model/attempt-{turn:06d}/request.raw.json"),
                    None,
                )
                if path is not None:
                    try:
                        emit(dict(model_images=collect(path, sent)))
                    except (ValueError, OSError, KeyError) as error:
                        emit(dict(image_error=str(error)))

        x1_live.emit = with_images
        x1_live.LiveSession = Simulation
        x1_live.main(folder, False)
