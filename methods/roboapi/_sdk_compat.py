"""Wire-compatible SDK shim for environments without the optional ``roboapi`` package.

When ``roboapi`` (``roboapi>=0.5.0,<0.6``) is installed in the Python environment,
all symbols are imported directly from the official ``roboapi`` package. When
``roboapi`` is absent (such as in headless CI / core ``.venv`` test runs), clean
wire-exact implementations of the client/plugin/console base classes are used so
all offline protocol, HTTP, console, recording, and plugin tests execute with zero
skips and zero ``sys.path`` hacks.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass, field, replace
import io
import json
from pathlib import Path
import re
import threading
import time
from typing import Any
import uuid

import httpx
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

try:
    from roboapi import dual_run as _sdk_dual_run
    from roboapi import policy as _sdk_policy
    from roboapi.calibration.robot_client import (
        DualRobotClient,
        decode_observation,
    )
    from roboapi.dual_policy import predict_dual
    from roboapi.errors import ControlNotReady
    from roboapi.hardware import (
        ArmConfig as RoboAPIArmConfig,
        ArmPlugin,
        CameraConfig as RoboAPICameraConfig,
        ComponentOption,
        ComponentPlugin,
        GripperConfig as RoboAPIGripperConfig,
    )
    from roboapi.policy.protocol import DualActionChunk, encode_dual_observation
    from roboapi.tasks import TaskArchive

    DualRunBase = _sdk_dual_run.DualRun
    OpenAIChatPolicyClientBase = _sdk_policy.OpenAIChatPolicyClient
    HAS_ROBOAPI_SDK = True

except ImportError:
    HAS_ROBOAPI_SDK = False

    class ControlNotReady(RuntimeError):
        """Device or controller is not ready for control."""

    @dataclass
    class RoboAPIArmConfig:  # type: ignore[no-redef]
        type: str = ""
        home_gripper: float = 1.0
        cartesian_speed: float = 0.05
        cartesian_angular_speed: float = 0.4
        blend_radius: float = 0.02

    @dataclass
    class RoboAPIGripperConfig:  # type: ignore[no-redef]
        type: str = ""
        full_travel_s: float = 1.0

    @dataclass
    class RoboAPICameraConfig:  # type: ignore[no-redef]
        type: str = ""
        stale_after_s: float = 0.5

    @dataclass
    class ComponentOption:  # type: ignore[no-redef]
        label: str
        config_type: type[Any]
        selectors: dict[str, str] = field(default_factory=dict)

    @dataclass
    class ArmPlugin:  # type: ignore[no-redef]
        options: tuple[ComponentOption, ...]
        create: Callable[..., Any]
        configure: Callable[..., Any]
        setup_notes: tuple[str, ...] = ()
        create_feedback: Callable[..., Any] | None = None
        configure_tool: Callable[..., Any] | None = None
        create_guiding: Callable[..., Any] | None = None

    @dataclass
    class ComponentPlugin:  # type: ignore[no-redef]
        options: tuple[ComponentOption, ...]
        create: Callable[..., Any]
        configure: Callable[..., Any]
        setup_notes: tuple[str, ...] = ()

    def decode_observation(observation: Any) -> dict[str, Any]:
        if not isinstance(observation, dict):
            raise ValueError("Observation must be a JSON object.")
        decoded = dict(observation)
        for view in ("ego", "left", "right"):
            name = f"camera_{view}"
            try:
                prefix, encoded = observation[name].split(",", 1)
                expected = {"data:image/jpeg;base64": "JPEG", "data:image/png;base64": "PNG"}[
                    prefix
                ]
                with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
                    if image.format != expected:
                        raise ValueError("unexpected image format")
                    decoded[name] = np.asarray(image.convert("RGB"))
            except (
                AttributeError,
                KeyError,
                OSError,
                SyntaxError,
                ValueError,
                Image.DecompressionBombError,
            ):
                raise ValueError(f"Provide a valid RGB PNG or JPEG for {name}.") from None
        return decoded

    @dataclass
    class _Motion:
        admitted: bool = False
        finished: bool = False
        confirmed: bool = False
        stopped: bool = False

    class DualRobotClient:  # type: ignore[no-redef]
        """HTTP client matching RoboAPI 0.5.0 ``DualRobotClient`` wire protocol."""

        def __init__(self, url: str) -> None:
            self._http = httpx.Client(base_url=url.rstrip("/"), timeout=5.0, trust_env=False)
            self._changed = threading.Condition()
            self._stop_lock = threading.Lock()
            self._motion: _Motion | None = None
            self._started: bool | None = None

        def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
            try:
                response = self._http.request(method, path, **kwargs)
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError("expected a JSON object")
                return data
            except httpx.HTTPStatusError as exc:
                raise RuntimeError(
                    f"Robot Client {method} {path} returned HTTP {exc.response.status_code}."
                ) from None
            except httpx.RequestError:
                raise RuntimeError(f"Robot Client {method} {path} did not respond.") from None
            except ValueError:
                raise RuntimeError(f"Robot Client {method} {path} returned invalid JSON.") from None

        def info(self) -> dict[str, Any]:
            data = self._request("GET", "/v1/info")
            state = data.get("control_state")
            if state is not None:
                if state not in {"started", "stopped"}:
                    raise RuntimeError("Robot Client info returned an invalid control_state.")
                self._started = state == "started"
            elif self._started is None:
                self._started = True
            return data

        @property
        def calibration_id(self) -> Any:
            return self.info().get("calibration_id")

        def control_state(self) -> str:
            self.info()
            return "started" if self._started else "stopped"

        def _require_started(self) -> None:
            if self._started is False:
                raise RuntimeError(
                    "Robot Client is stopped. Start it before reading or moving the robot."
                )

        def observe(self) -> dict[str, Any]:
            self._require_started()
            return decode_observation(self._request("GET", "/v1/observation"))

        def dispatch(
            self,
            actions: dict[str, np.ndarray],
            *,
            stop_event: threading.Event,
        ) -> tuple[int, bool]:
            self._require_started()
            rows = len(actions["left_arm"])
            payload = {name: np.asarray(values).tolist() for name, values in actions.items()}
            return self._execute("/v1/actions", payload, rows, stop_event, 5.0 + rows / 10.0)

        def _execute(
            self,
            path: str,
            payload: dict[str, Any],
            rows: int | None,
            stop_event: threading.Event,
            timeout: float,
        ) -> tuple[int, bool]:
            with self._changed:
                if stop_event.is_set():
                    return 0, False
                if self._motion is not None:
                    raise RuntimeError("Stop the previous Robot Client action before starting another.")
                motion = self._motion = _Motion()
            confirmed = False
            try:
                with self._http.stream("POST", path, json=payload, timeout=timeout) as response:
                    if response.is_error:
                        confirmed = True
                        message = f"Robot Client POST {path} returned HTTP {response.status_code}"
                        try:
                            response.read()
                            rejection = response.json()
                        except (httpx.RequestError, ValueError):
                            rejection = None
                        detail = rejection.get("error") if isinstance(rejection, dict) else None
                        if isinstance(detail, str) and detail.strip():
                            raise RuntimeError(f"{message}: {detail.strip()[:400]}")
                        raise RuntimeError(f"{message}.")
                    with self._changed:
                        motion.admitted = True
                        self._changed.notify_all()
                    response.read()
                    receipt = response.json()
                    if not isinstance(receipt, dict):
                        raise ValueError("invalid motion receipt")
                    if error := receipt.get("error"):
                        raise RuntimeError(f"Robot Client POST {path}: {error}")
                    status = receipt.get("status")
                    executed = receipt.get("executed_steps") if rows is not None else 0
                    if status not in ("completed", "interrupted") or (
                        rows is not None
                        and (
                            type(executed) is not int
                            or not (0 <= executed <= rows)
                            or (status == "completed" and executed != rows)
                        )
                    ):
                        raise ValueError("invalid motion receipt")
                    confirmed = True
                    return executed, status == "completed"
            except (httpx.RequestError, ValueError) as exc:
                raise RuntimeError(
                    f"Robot Client POST {path} did not return a valid motion receipt."
                ) from exc
            finally:
                with self._changed:
                    motion.finished = True
                    motion.confirmed = confirmed
                    self._changed.notify_all()
                with self._stop_lock, self._changed:
                    if confirmed or motion.stopped:
                        if self._motion is motion:
                            self._motion = None
                if not confirmed and not motion.stopped:
                    self._stop(motion)

        def stop(self) -> None:
            self._stop()

        def _stop(self, expected: _Motion | None = None) -> None:
            with self._stop_lock:
                with self._changed:
                    motion = self._motion
                    if expected is not None and motion is not expected:
                        return
                    if motion is not None and motion.stopped:
                        self._started = False
                        return
                    if motion is not None and not self._changed.wait_for(
                        lambda: motion.admitted or motion.finished, timeout=2.0
                    ):
                        raise RuntimeError(
                            "Robot Client stop was not confirmed. Motion admission is pending."
                        )
                    if motion is not None and motion.confirmed:
                        return
                try:
                    response = self._request("POST", "/v1/stop", json={}, timeout=3.0)
                    if response.get("status") != "stopped":
                        raise RuntimeError("Invalid stop receipt.")
                except RuntimeError as exc:
                    raise RuntimeError(f"Robot Client stop was not confirmed. {exc}") from None
                self._started = False
                with self._changed:
                    if motion is not None and not motion.admitted:
                        raise RuntimeError(
                            "Robot Client stop was not confirmed for the motion. Reconnect to verify its state."
                        )
                    if motion is not None:
                        motion.stopped = True
                    if motion is not None and motion.finished:
                        self._motion = None

        def close(self) -> None:
            self._http.close()

    def _wxyz_pose7_to_pose9(poses: np.ndarray) -> np.ndarray:
        arr = np.asarray(poses, dtype=float)
        single = arr.ndim == 1
        rows = arr[None, :] if single else arr
        out = np.zeros((len(rows), 9), dtype=float)
        for idx, p in enumerate(rows):
            xyzw = [p[4], p[5], p[6], p[3]]
            rot = Rotation.from_quat(xyzw).as_matrix()
            out[idx, :3] = p[:3]
            out[idx, 3:6] = rot[:, 0]
            out[idx, 6:9] = rot[:, 1]
        return out[0] if single else out

    def _rotate_ee(poses: np.ndarray, rotations: np.ndarray) -> Any:
        arr = np.asarray(poses, dtype=float)
        if rotations.ndim == 3:
            return tuple(_rotate_ee(arr[i], rotations[i]) for i in range(2))
        single = arr.ndim == 1
        rows = arr[None, :] if single else arr
        out = rows.copy()
        for idx, p in enumerate(rows):
            xyzw = [p[4], p[5], p[6], p[3]]
            rot = Rotation.from_quat(xyzw).as_matrix() @ rotations
            q_xyzw = Rotation.from_matrix(rot).as_quat()
            out[idx, 3:] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
        return out[0] if single else out

    @dataclass(frozen=True)
    class DualActionChunk:  # type: ignore[no-redef]
        left_arm: np.ndarray
        left_gripper: np.ndarray
        right_arm: np.ndarray
        right_gripper: np.ndarray
        action_fps: float
        infer_ms: float
        instruction: str
        request_id: str | None = None
        request_ms: float | None = None
        session_id: str | None = None
        session_turn: int | None = None
        warnings: tuple[dict[str, Any], ...] = ()

        @property
        def action_dt(self) -> float:
            return 1.0 / self.action_fps

        def __len__(self) -> int:
            return len(self.left_arm)

    def encode_dual_observation(
        left_pose7: np.ndarray,
        left_gripper: float,
        right_pose7: np.ndarray,
        right_gripper: float,
        images: tuple[np.ndarray, np.ndarray, np.ndarray],
        instruction: str,
        image_height: int | None,
    ) -> dict[str, Any]:
        if not (0.0 <= left_gripper <= 1.0 and 0.0 <= right_gripper <= 1.0):
            raise ValueError("gripper must be in [0,1]")
        state = np.concatenate(
            [
                np.r_[_wxyz_pose7_to_pose9(left_pose7), left_gripper],
                np.r_[_wxyz_pose7_to_pose9(right_pose7), right_gripper],
            ]
        )
        content: list[dict[str, Any]] = [
            {"type": "text", "text": json.dumps({"instruction": instruction, "state": state.tolist()})}
        ]
        for frame in images:
            im = Image.fromarray(np.asarray(frame, dtype=np.uint8))
            if image_height is not None and im.height != image_height:
                width = max(1, round(im.width * image_height / im.height))
                im = im.resize((width, image_height), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": url}})
        return {"role": "user", "content": content}

    def predict_dual(
        policy_client: Any,
        rotations: np.ndarray,
        state: np.ndarray,
        poses: np.ndarray,
        images: tuple[Any, Any, Any],
        instruction: str,
        chunk_range: tuple[int, int],
    ) -> tuple[DualActionChunk, dict[str, np.ndarray]]:
        start, end = int(chunk_range[0]), int(chunk_range[1])
        left, right = _rotate_ee(poses, rotations)
        chunk = policy_client.infer_dual(
            left_pose7=left,
            left_gripper=float(state[9]),
            right_pose7=right,
            right_gripper=float(state[19]),
            head=images[0],
            left_wrist=images[1],
            right_wrist=images[2],
            instruction=instruction,
        )
        if start >= len(chunk):
            raise RuntimeError(
                f"Policy returned {len(chunk)} actions, but the configured range starts at {start}."
            )
        end = min(end, len(chunk))
        selected = replace(
            chunk,
            left_arm=chunk.left_arm[start:end],
            left_gripper=chunk.left_gripper[start:end],
            right_arm=chunk.right_arm[start:end],
            right_gripper=chunk.right_gripper[start:end],
        )
        return selected, {
            "left_arm": _wxyz_pose7_to_pose9(_rotate_ee(selected.left_arm, rotations[0].T)),
            "left_gripper": np.asarray(selected.left_gripper)[:, None],
            "right_arm": _wxyz_pose7_to_pose9(_rotate_ee(selected.right_arm, rotations[1].T)),
            "right_gripper": np.asarray(selected.right_gripper)[:, None],
        }

    def _atomic_write_json(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    class TaskArchive:  # type: ignore[no-redef]
        def __init__(self, root: str | Path) -> None:
            self.root = Path(root).expanduser()
            self.root.mkdir(parents=True, exist_ok=True)
            self._lock = threading.RLock()
            self._tasks: dict[str, dict[str, Any]] = {}
            self._active: tuple[str, float] | None = None
            self._state_path = self.root / "settings.json"
            self._state: dict[str, Any] = {"enabled": True, "current_id": None}
            if self._state_path.exists():
                self._state.update(json.loads(self._state_path.read_text(encoding="utf-8")))

        def _save(self, task: dict[str, Any]) -> None:
            _atomic_write_json(self.root / task["id"] / "metadata.json", task)

        def current(self) -> dict[str, Any] | None:
            with self._lock:
                cid = self._state.get("current_id")
                task = self._tasks.get(cid) if cid else None
                return dict(task) if task else None

        def settings(self, enabled: bool | None = None) -> dict[str, Any]:
            with self._lock:
                if enabled is not None:
                    if not isinstance(enabled, bool):
                        raise ValueError("enabled must be a boolean")
                    self._state["enabled"] = enabled
                    _atomic_write_json(self._state_path, self._state)
                return {"enabled": self._state["enabled"]}

        def begin(
            self,
            instruction: str,
            model: str | None = None,
            source: str = "web",
            camera: Any = None,
            *,
            new_task: bool = False,
        ) -> dict[str, Any]:
            instruction = instruction.strip()
            with self._lock:
                if self._active is not None:
                    raise RuntimeError("a task is already running")
                now = time.time()
                cid = self._state.get("current_id")
                task = self._tasks.get(cid) if cid else None
                if new_task or task is None or task["instruction"] != instruction:
                    task = {
                        "id": uuid.uuid4().hex,
                        "instruction": instruction,
                        "model": model,
                        "source": source,
                        "created_at": now,
                        "updated_at": now,
                        "elapsed_s": 0.0,
                        "runs": 0,
                        "rating": None,
                        "note": "",
                        "stop_reason": None,
                        "active": False,
                        "recording": "off",
                        "recording_error": None,
                        "infer_ms": None,
                    }
                    (self.root / task["id"] / ".segments").mkdir(parents=True, exist_ok=True)
                else:
                    task = dict(task)
                record = bool(self._state["enabled"] and camera is not None)
                task.update(
                    active=True,
                    updated_at=now,
                    model=model,
                    source=source,
                    runs=task["runs"] + 1,
                    stop_reason=None,
                    recording="recording" if record else "off",
                    recording_error=None,
                )
                state = {**self._state, "current_id": task["id"]}
                self._save(task)
                _atomic_write_json(self._state_path, state)
                self._tasks[task["id"]] = task
                self._state = state
                self._active = (task["id"], time.monotonic())
                return dict(task)

        def finish(self, reason: str | None = None, infer_ms: float | None = None) -> dict[str, Any] | None:
            with self._lock:
                if self._active is None:
                    return self.current()
                task_id, started = self._active
                self._active = None
                task = self._tasks[task_id]
                task.update(
                    active=False,
                    updated_at=time.time(),
                    stop_reason=reason,
                    elapsed_s=round(task["elapsed_s"] + time.monotonic() - started, 2),
                    infer_ms=infer_ms,
                    recording="off" if task["recording"] == "off" else "ready",
                )
                self._save(task)
                return dict(task)

        def close(self) -> None:
            self.finish("shutdown")

    class _RunRecords:
        def __init__(self) -> None:
            self.events: list[tuple[str, str]] = []
            self.phase = "idle"

        def event(self, message: str, level: str = "info") -> None:
            self.events.append((level, message))

        def begin_inference(self, *args: Any) -> None:
            pass

        def set_phase(self, phase: str, infer_ms: float | None = None) -> None:
            self.phase = phase

        def record_inference(self, *args: Any, **kwargs: Any) -> None:
            pass

        def snapshot(self) -> dict[str, Any]:
            return {"phase": self.phase}

    class OpenAIChatPolicyClientBase:  # type: ignore[no-redef]
        def __init__(
            self,
            url: str,
            token_file: str = "",
            model: str = "",
            *,
            image_height: int | None = 360,
            timeout_s: float = 30.0,
            use_env_proxy: bool = True,
            api_key: str | None = None,
            robot: str | None = None,
        ) -> None:
            if robot is not None and (
                not isinstance(robot, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", robot)
            ):
                raise ValueError("robot must be a public robot name")
            self._url = url
            self._token_file = token_file
            self._api_key = api_key
            self._model = model
            self._robot = robot
            self._image_height = image_height
            self._timeout_s = float(timeout_s)
            self._use_env_proxy = use_env_proxy
            self._session_lock = threading.RLock()

        def infer_dual(self, **kwargs: Any) -> DualActionChunk:
            raise NotImplementedError("Live OpenAI policy inference requires roboapi SDK or a mock")

    class DualRunBase:  # type: ignore[no-redef]
        def __init__(
            self,
            device: Any,
            policy_factory: Any,
            *,
            model: str,
            robot: str | None,
            url: str,
            token_configured: bool,
            data_dir: Path,
            calibration: Any,
        ) -> None:
            self.device = device
            self.policy_factory = policy_factory
            self.policy: Any = None
            self.model = model
            self.robot = robot
            self.chunk_range: tuple[int, int] = (0, 16)
            self.calibration = calibration
            self.tasks = TaskArchive(Path(data_dir) / "tasks")
            self.records = _RunRecords()
            self._policy_config = {
                "url": url,
                "model": model,
                "api_key_configured": token_configured,
                "policy_ready": token_configured,
                "inter_chunk_pause_s": 0,
            }
            self._lock = threading.RLock()
            self._command_lock = threading.Lock()
            self._observation_lock = threading.Lock()
            self._abort = threading.Event()
            self._thread: threading.Thread | None = None
            self._mode = "idle"
            self._closed = False
            self._robot_started: bool | None = None
            self._robot_state_checked_at = 0.0
            self._latest: Any = None
            self._observed_at = 0.0
            self._camera_error: str | None = None
            self._started = 0.0
            self._instruction = ""
            self._rounds = 0
            self._executed_steps = 0
            self._request_id: str | None = None
            self._error: str | None = None

        def _robot_control_state(self, *, refresh: bool = False) -> bool:
            now = time.monotonic()
            with self._lock:
                cached = self._robot_started
                checked_at = self._robot_state_checked_at
            if not refresh and cached is not None and now - checked_at < 0.8:
                return cached
            try:
                started = self.device.control_state() == "started"
            except (AttributeError, RuntimeError, ValueError):
                started = False
            with self._lock:
                self._robot_started = started
                self._robot_state_checked_at = now
                if not started:
                    self._latest = None
                    self._observed_at = 0.0
            return started

        def start(self, instruction: str, *, new_task: bool = False) -> dict[str, Any]:
            if not isinstance(instruction, str) or not (1 <= len(instruction.strip()) <= 1000):
                raise ValueError("Instruction must contain 1–1000 characters.")
            with self._command_lock:
                if not self._robot_control_state():
                    raise RuntimeError("Start the Robot Client before sending a prompt.")
                with self._lock:
                    if self._closed or self._mode != "idle":
                        raise RuntimeError("Stop the current run and wait for it to finish.")
                    rotations = np.stack([np.eye(3), np.eye(3)])
                    self.policy = self.policy_factory(self.robot)
                    self.tasks.begin(instruction, self.model, camera=self, new_task=new_task)
                    self._instruction = instruction.strip()
                    self._rounds = self._executed_steps = 0
                    self._request_id = self._error = None
                    self._started = time.monotonic()
                    self._abort.clear()
                    self._mode = "running"
                    self._thread = threading.Thread(
                        target=self._run,
                        args=(rotations,),
                        name="dual-policy-loop",
                        daemon=True,
                    )
                    self._thread.start()
                    return self.status()

        def _run(self, rotations: Any) -> None:
            raise NotImplementedError

        def status(self) -> dict[str, Any]:
            robot_started = self._robot_control_state()
            with self._lock:
                task = self.tasks.current()
                return {
                    "mode": self._mode,
                    "model": self.model,
                    "robot": self.robot,
                    "instruction": self._instruction,
                    "rounds": self._rounds,
                    "executed_steps": self._executed_steps,
                    "request_id": self._request_id,
                    "last_error": self._error,
                    "robot_started": robot_started,
                    "task_id": task["id"] if task else None,
                    **self.records.snapshot(),
                }
