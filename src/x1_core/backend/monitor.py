"""Control Hub HTTP monitor client and synchronized head RGB-D observation helper."""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
import io
import json
from typing import Any
import urllib.request

from PIL import Image

from x1_core.kinematics.grippers import ARM_NAMES, GripperMapper
from x1_core.profile import RobotProfile
from x1_core.remote.ssh import HeadRGBDCapture, capture_head_rgbd
from x1_core.services import ServiceConfig, load_services_config


MONITOR_CAMERA_SOURCES: dict[str, str] = {
    "ego": "head",
    "left": "left_wrist",
    "right": "right_wrist",
}

DEFAULT_HEAD_RGB_SIZE_WH: tuple[int, int] = (448, 252)


def decode_head_rgb(
    packet: HeadRGBDCapture | Mapping[str, Any],
    size_wh: tuple[int, int] | None = DEFAULT_HEAD_RGB_SIZE_WH,
) -> Image.Image:
    """Decode JPEG bytes from a head RGB-D capture packet and optionally resize to ``size_wh``."""
    if isinstance(packet, HeadRGBDCapture):
        return packet.decode_rgb(size_wh)
    raw = packet["jpg"]
    jpg_bytes = raw if isinstance(raw, (bytes, bytearray)) else raw.tobytes()
    with Image.open(io.BytesIO(jpg_bytes)) as img:
        rgb = img.convert("RGB")
        return rgb.resize(size_wh) if size_wh is not None else rgb


def _default_json_opener(url: str, timeout_s: float) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout_s) as response:
        return json.load(response)


class MonitorClient:
    """Read-only HTTP client querying ``<control_hub_url>/monitor`` for wrist RGB and state."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        services: ServiceConfig | None = None,
        timeout_s: float = 4.0,
        opener: Callable[[str, float], Mapping[str, Any]] | None = None,
    ) -> None:
        if base_url is None:
            cfg = services if services is not None else load_services_config()
            base_url = cfg.control_hub_url
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._opener = opener if opener is not None else _default_json_opener

    @property
    def monitor_url(self) -> str:
        return f"{self.base_url}/monitor"

    def fetch_monitor_json(self) -> dict[str, Any]:
        return dict(self._opener(self.monitor_url, self.timeout_s))

    def observe(
        self,
        *,
        head: Image.Image | None = None,
        profile: RobotProfile | None = None,
    ) -> tuple[dict[str, Image.Image], dict[str, Any]]:
        """Read wrist/head RGB frames and arm/joint feedback from Control Hub ``/monitor``."""
        data = self.fetch_monitor_json()
        images: dict[str, Image.Image] = {}
        ages: dict[str, float | None] = {}
        for source, name in MONITOR_CAMERA_SOURCES.items():
            if name == "head" and head is not None:
                images[name] = head
                ages[name] = None
                continue
            encoded = data["frames"][source].split(",", 1)[-1]
            jpeg = base64.b64decode(encoded)
            with Image.open(io.BytesIO(jpeg)) as image:
                images[name] = image.convert("RGB")
            ages[name] = data["ages"][source]

        arms: dict[str, dict[str, Any]] = {}
        for side, arm_raw in zip(ARM_NAMES, data["arms"]):
            jaw = float(arm_raw["jaw"])
            if profile is not None:
                opening = GripperMapper(profile.grippers[side]).observe(jaw)
            else:
                opening = jaw / 100.0
            arms[side] = {
                "base_T_ee_xyz_m_xyzw": list(arm_raw["pose"]),
                "opening": opening,
                "grasped": bool(arm_raw["grasped"]),
                "running": bool(arm_raw["running"]),
            }

        info: dict[str, Any] = {
            "arms": arms,
            "joints": list(data["joints"]),
            "sequence": data["sequence"],
            "age_s": data["age"],
            "image_age_s": ages,
            "ready": data["ready"],
            "busy": data["busy"],
        }
        return images, info


def observe_with_head_rgbd(
    profile: RobotProfile,
    monitor_client: MonitorClient | None = None,
    *,
    head_size_wh: tuple[int, int] | None = DEFAULT_HEAD_RGB_SIZE_WH,
    capture_fn: Callable[[RobotProfile], HeadRGBDCapture | Mapping[str, Any]] = capture_head_rgbd,
) -> tuple[dict[str, Image.Image], dict[str, Any], dict[str, Any]]:
    """Pair a synchronized onboard head RGB-D capture with Control Hub wrist RGB & joint feedback."""
    client = monitor_client if monitor_client is not None else MonitorClient()
    captured = capture_fn(profile)
    if isinstance(captured, HeadRGBDCapture):
        packet = captured.as_packet_dict()
        head_img = captured.decode_rgb(head_size_wh)
    else:
        packet = dict(captured)
        head_img = decode_head_rgb(packet, head_size_wh)

    images, info = client.observe(head=head_img, profile=profile)
    info["head_pair_timestamp_ns"] = int(packet["stamp"])
    info["depth_source"] = "head"
    mm = packet["mm"]
    info["depth_size_wh"] = [int(mm.shape[1]), int(mm.shape[0])]
    return images, info, packet


__all__ = [
    "DEFAULT_HEAD_RGB_SIZE_WH",
    "MONITOR_CAMERA_SOURCES",
    "MonitorClient",
    "decode_head_rgb",
    "observe_with_head_rgbd",
]
