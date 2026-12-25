"""Right-arm RoboAPI hardware plugin with profile-driven dynamic connection IDs."""

from __future__ import annotations

import atexit
import base64
from collections.abc import Mapping
from dataclasses import dataclass
import io
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from PIL import Image

from methods.roboapi._sdk_compat import (
    ArmPlugin,
    ComponentOption,
    ComponentPlugin,
    ControlNotReady,
    RoboAPIArmConfig,
    RoboAPICameraConfig,
    RoboAPIGripperConfig,
)
from methods.roboapi.backend import (
    DEFAULT_ROBOT_PROFILE_ID,
    Backend,
    coerce_profile,
    resolve_default_runtime_dir,
)
from x1_core.kinematics.transforms import matrix_to_pose, pose9_to_matrix
from x1_core.profile import RobotProfile
from x1_core.remote.ssh import Feed, build_worker_ssh_command


ENV_SINGLE_ARM_RUNTIME_DIR = "X1_SINGLE_ARM_RUNTIME_DIR"


def resolve_single_arm_runtime_dir(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env_override = os.environ.get(ENV_SINGLE_ARM_RUNTIME_DIR, "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    return resolve_default_runtime_dir() / "single-right"


@dataclass
class RightArmConfig(RoboAPIArmConfig):
    type: str = "x1_right"
    source_config: str = DEFAULT_ROBOT_PROFILE_ID

    @property
    def connection_id(self) -> str:
        prof = coerce_profile(self.source_config)
        return f"{prof.machine_id}/right/{prof.arms['right'].flange_frame}"


@dataclass
class RightGripperConfig(RoboAPIGripperConfig):
    type: str = "x1_right"
    source_config: str = DEFAULT_ROBOT_PROFILE_ID

    @property
    def connection_id(self) -> str:
        prof = coerce_profile(self.source_config)
        return f"{prof.machine_id}/right/gripper"


@dataclass
class RightCameraConfig(RoboAPICameraConfig):
    type: str = "x1_right"
    source_config: str = DEFAULT_ROBOT_PROFILE_ID

    @property
    def connection_id(self) -> str:
        prof = coerce_profile(self.source_config)
        pair_id = prof.cameras.pairs["hands"]["right"]
        return f"{prof.machine_id}/handcam/pair{pair_id}/left-eye-camera1"


def configure(option: Any, setup: Any) -> Any:
    return option.config_type()


def arm_plugin() -> ArmPlugin:
    return ArmPlugin(
        options=(ComponentOption("X1 right arm", RightArmConfig),),
        create=RightArm,
        create_feedback=RightFeedback,
        configure=configure,
    )


def gripper_plugin() -> ComponentPlugin:
    return ComponentPlugin(
        options=(ComponentOption("X1 right gripper", RightGripperConfig),),
        create=RightGripper,
        configure=configure,
    )


def camera_plugin() -> ComponentPlugin:
    return ComponentPlugin(
        options=(ComponentOption("X1 right wrist camera", RightCameraConfig),),
        create=RightCamera,
        configure=configure,
    )


_hubs: dict[tuple[str, str], Hub] = {}
_lock = threading.Lock()


def hub(
    profile_or_id: RobotProfile | str | Path = DEFAULT_ROBOT_PROFILE_ID,
    *,
    runtime_dir: str | Path | None = None,
) -> Hub:
    prof = coerce_profile(profile_or_id)
    rt = resolve_single_arm_runtime_dir(runtime_dir)
    key = (str(prof.source_path or prof.profile_id), str(rt))
    with _lock:
        if key not in _hubs:
            _hubs[key] = Hub(prof, runtime_dir=rt)
        return _hubs[key]


class Hub:
    def __init__(
        self,
        profile_or_id: RobotProfile | str | Path = DEFAULT_ROBOT_PROFILE_ID,
        *,
        runtime_dir: str | Path | None = None,
    ) -> None:
        prof = coerce_profile(profile_or_id, camera_width=1280, camera_fps=10.0)
        self.runtime_dir = resolve_single_arm_runtime_dir(runtime_dir)
        self.backend = Backend(prof, self.runtime_dir / "feedback")
        self.lock = threading.Lock()
        self.started = False
        atexit.register(self.backend.close)

    def start(self) -> None:
        with self.lock:
            if self.started:
                return
            self.started = True
            b = self.backend
            right_pair = b.profile.cameras.pairs["hands"]["right"]
            for name, mode, pairs, hand in [
                ("state", "state", None, False),
                ("hands", "cameras", {"right": right_pair}, True),
            ]:

                def on_error(message: str, stream_name: str = name) -> None:
                    with b.lock:
                        b.errors[stream_name] = message

                argv = build_worker_ssh_command(
                    b.profile,
                    mode,
                    pairs=pairs,
                    hand=hand,
                    session_store=b.session_store,
                )
                b.feeds.append(Feed(argv, b.update, on_error))

    def current(self) -> dict[str, Any]:
        return self.backend.current()

    def wait_state(self) -> dict[str, Any]:
        self.start()
        deadline = time.monotonic() + 8.0
        while True:
            try:
                return self.current()
            except RuntimeError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)

    def device(self) -> dict[str, Any]:
        p = self.backend.profile
        right_arm = p.arms["right"]
        return {
            "machine_id": p.machine_id,
            "model_digest": p.expected_model_digest,
            "arm_id": right_arm.arm_id,
            "flange_frame": right_arm.flange_frame,
            "geometry": {
                "flange_frame": right_arm.flange_frame,
                "ee_frame": right_arm.ee_frame,
                "base_in_native_xyzw": list(right_arm.base_in_native_xyzw),
                "flange_to_ee_xyzw": list(right_arm.flange_to_ee_xyzw),
            },
        }

    def pose(self, data: Mapping[str, Any] | None = None) -> np.ndarray:
        d = self.current() if data is None else data
        t = pose9_to_matrix(
            self.backend.frame_maps["right"].observe(d["robot_info"]["arms"][1]["ee_xquat_in_base"])
        )
        p = matrix_to_pose(t)
        return np.array(p[:3] + [p[6]] + p[3:6])  # SDK WXYZ, KSystem XYZW


class RightFeedback:
    live = False
    last_error: str | None = None

    def __init__(self, cfg: RightArmConfig) -> None:
        self.cfg = cfg
        self.hub = hub(cfg.source_config)

    def connect(self) -> None:
        self.hub.wait_state()
        self.live = True
        self.last_error = None

    def disconnect(self) -> None:
        self.live = False

    def validate_device(self, device: Any) -> None:
        if device != self.hub.device():
            raise ValueError("Right-arm identity or flange geometry changed")

    def snapshot(self) -> dict[str, Any]:
        if not self.live:
            raise ControlNotReady("Right feedback is disconnected")
        d = self.hub.current()
        info = d["robot_info"]
        arm = info["arms"][1]
        return {
            "pose": self.hub.pose(d).tolist(),
            "timestamp": int(info["sample_timestamp_ns"]) / 1e9,
            "device": self.hub.device(),
            "has_errors": bool(
                arm["faulted"]
                or arm["disabled"]
                or info["sensor_stale"]
                or info["controller_running"]
                or any(x["running"] for x in info["arms"])
            ),
        }


class RightArm:
    live = False
    last_error: str | None = None

    def __init__(self, cfg: RightArmConfig, tool: Any) -> None:
        self.cfg = cfg
        self.hub = hub(cfg.source_config)

    def connect(self, *, calibration: bool = False) -> None:
        if not calibration:
            raise ControlNotReady("Right-arm plugin is read-only unless live calibration is enabled")
        self.hub.wait_state()
        self.live = True
        self.last_error = None

    def disconnect(self) -> None:
        self.live = False

    def get_joints(self) -> np.ndarray:
        return np.array(self.hub.current()["robot_info"]["arms"][1]["qpos"])

    def get_eef_pose(self) -> np.ndarray:
        return self.hub.pose()

    def servo_pose(
        self,
        pose7_wxyz: Any,
        twist: Any = None,
        *,
        position_only: bool = False,
    ) -> None:
        if not self.live:
            raise ControlNotReady("Right arm motion is disabled (live=False)")
        p = np.asarray(pose7_wxyz, dtype=float)
        if p.shape != (7,) or not np.isfinite(p).all() or abs(float(np.linalg.norm(p[3:])) - 1.0) > 1e-3:
            raise ValueError("Invalid target pose")

    def validate_calibration(self, device: Any) -> None:
        RightFeedback(self.cfg).validate_device(device)

    def recover(self, should_stop: Any = None) -> None:
        raise ControlNotReady("No automatic reset or recovery; inspect KSystem Host")


class RightGripper:
    live = False
    last_error: str | None = None

    def __init__(self, cfg: RightGripperConfig) -> None:
        self.hub = hub(cfg.source_config)

    def connect(self) -> None:
        raise ControlNotReady("Right gripper motion is disabled in preview mode")

    def disconnect(self) -> None:
        self.live = False

    def get_ratio(self) -> float:
        b = self.hub.backend
        return b.grippers["right"].observe(b.current()["robot_info"]["arms"][1]["gripper_angle"])

    def set_ratio(self, ratio: float) -> None:
        raise ControlNotReady("Right gripper motion is disabled")

    def move_blocking(self, ratio: float, should_stop: Any = None) -> None:
        self.set_ratio(ratio)

    def recover(self) -> None:
        raise ControlNotReady("Automatic gripper recovery is unavailable")


class RightCamera:
    live = False
    last_error: str | None = None

    def __init__(self, cfg: RightCameraConfig) -> None:
        self.cfg = cfg
        self.hub = hub(cfg.source_config)
        self.cached_key: tuple[Any, Any] | None = None
        self.cached: np.ndarray | None = None

    def connect(self) -> None:
        self.hub.start()
        deadline = time.monotonic() + 8.0
        while True:
            try:
                self.read()
                self.live = True
                self.last_error = None
                return
            except RuntimeError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)

    def disconnect(self) -> None:
        self.live = False

    def _frame(self) -> tuple[dict[str, Any], float, float]:
        b = self.hub.backend
        with b.lock:
            if "right" not in b.images:
                raise RuntimeError("Waiting for right wrist camera")
            f, received = b.images["right"]
        expected_pair = getattr(b, "profile", None)
        pair_id = expected_pair.cameras.pairs["hands"]["right"] if expected_pair is not None else 0
        if f["pair_id"] != pair_id or f["camera_id"] != 1:
            raise RuntimeError("Right wrist camera identity changed")
        captured = received - f["source_age_s"]
        age = time.monotonic() - captured
        if not (0.0 <= age <= self.cfg.stale_after_s):
            raise RuntimeError("Right wrist image is stale")
        return f, age, captured

    def read(self) -> tuple[np.ndarray, float]:
        f, age, _ = self._frame()
        key = (f["stream_id"], f["capture_seq"])
        if key != self.cached_key:
            img = Image.open(io.BytesIO(base64.b64decode(f["image"].split(",", 1)[1]))).convert("RGB")
            self.cached = np.asarray(img)
            self.cached_key = key
        assert self.cached is not None
        if self.cached.shape != (720, 1280, 3):
            raise RuntimeError("Expected native 1280x720 right wrist image")
        return self.cached, age

    def read_after(
        self,
        after: float | None,
        timeout_s: float,
        should_stop: Any = None,
    ) -> tuple[np.ndarray, float] | None:
        deadline = time.monotonic() + timeout_s
        while True:
            if should_stop is not None and should_stop():
                return None
            _, _, captured = self._frame()
            if after is None or captured > after:
                return self.read()
            if time.monotonic() >= deadline:
                raise RuntimeError("No fresh right wrist image")
            time.sleep(0.01)
