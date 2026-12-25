"""X1 HTTP client and StationServer adapter for Ora. Task lifecycle is owned by Ora."""

from __future__ import annotations

import base64
from collections.abc import Mapping
import json
import logging
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np

from methods.ora._upstream import resolve_ora_frames_path
from methods.ora.bridge import (
    DEFAULT_ROBOT_PROFILE_ID,
    KEYS,
    PRESETS,
    SHAPES,
    Anchor,
    station_images,
)
from x1_core.profile import RobotProfile, load_profile
from x1_core.services import load_services_config


class Client:
    """Loopback HTTP client talking to the X1 Robot Client `/v1/` endpoints."""

    def __init__(self, url_or_port: str | int | None = None) -> None:
        if url_or_port is None:
            root = load_services_config().roboapi_client_url.rstrip("/")
        elif isinstance(url_or_port, int) or (isinstance(url_or_port, str) and url_or_port.isdigit()):
            host = load_services_config().local_host
            root = f"http://{host}:{int(url_or_port)}"
        else:
            root = str(url_or_port).rstrip("/")
        self.base = root if root.endswith("/v1/") else (root + "/" if root.endswith("/v1") else f"{root}/v1/")

    def request(self, route: str, data: Mapping[str, Any] | None = None) -> dict[str, Any]:
        req = urllib.request.Request(
            self.base + route.lstrip("/"),
            data=None if data is None else json.dumps(dict(data), allow_nan=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        capture = route == "ora/observation" and data is None
        started = time.monotonic()
        timeout = 100.0 if route == "actions" else 5.0
        waiting = False
        while True:
            try:
                with opener.open(req, timeout=timeout) as response:
                    result = json.load(response)
                if waiting:
                    logging.info("X1 observation recovered after %.2fs", time.monotonic() - started)
                return result
            except urllib.error.HTTPError as exc:
                with exc:
                    reason = str(json.load(exc).get("error"))
                remaining = 15.0 - (time.monotonic() - started)
                transient = (
                    reason.startswith(
                        (
                            "Camera capture estimates too far apart (",
                            "Stale camera ",
                            "Waiting for camera ",
                        )
                    )
                    or reason == "Controller state is stale"
                )
                if not (capture and exc.code == 409 and transient and remaining > 0.1):
                    raise RuntimeError(f"X1 HTTP {exc.code}: {reason}") from exc
                if not waiting:
                    logging.warning("Waiting for fresh X1 observation: %s", reason)
                    waiting = True
                time.sleep(0.1)
                timeout = min(5.0, remaining - 0.1)


class X1Station:
    """Ora ``StationServer`` backend translating relative grasp deltas into X1 Robot Client HTTP calls."""

    name = "KSystem X1"

    def __init__(
        self,
        client: Client | None = None,
        *,
        frames_path: str | Path | None = None,
        profile: RobotProfile | str | Path | None = None,
    ) -> None:
        self.client = client or Client()
        self.profile = (
            profile
            if isinstance(profile, RobotProfile)
            else load_profile(DEFAULT_ROBOT_PROFILE_ID if profile is None else profile)
        )
        resolved_frames = (
            Path(frames_path).expanduser().resolve()
            if frames_path is not None
            else resolve_ora_frames_path()
        )
        self.frames = json.loads(resolved_frames.read_text(encoding="utf-8"))
        self.sample: Anchor | None = None

    def describe(self) -> dict[str, Any]:
        return {
            "state_dim": 20,
            "shapes": SHAPES,
            "hardware_lease": True,
            "rig": "X1",
            "backgrounds": [],
            "catalog": [],
            "variants": [],
            "preset": "real",
            "presets": {"real": PRESETS["real"]},
        }

    @staticmethod
    def images(obs: Mapping[str, Any]) -> list[np.ndarray]:
        return station_images(
            [base64.b64decode(obs["camera_" + k].split(",")[-1]) for k in KEYS]
        )

    def views(self) -> list[np.ndarray]:
        return self.images(self.client.request("observation"))

    def joints(self) -> np.ndarray:
        info = self.client.request("diagnostics")["robot_info"]
        return np.array([q for arm in info["arms"] for q in arm["qpos"]], dtype=np.float32)

    def capture(self) -> dict[str, Any]:
        self.sample = None
        snap = self.client.request("ora/observation")
        transform = Anchor(snap["robot_info"], self.frames, profile=self.profile)
        self.sample = transform
        return {
            "images": self.images(snap["observation"]),
            "state": transform.state,
            "q": np.concatenate([arm["qpos"] for arm in snap["robot_info"]["arms"]]),
        }

    def execute(
        self,
        actions: Any,
        anchor: np.ndarray | None,
        on_tick: Any,
        speed: float = 1.0,
    ) -> dict[str, Any]:
        if self.sample is None:
            raise RuntimeError("Ora observation missing; capture before execute")
        transform = self.sample
        self.sample = None
        if anchor is not None and not np.array_equal(anchor, transform.state):
            raise ValueError("Mismatched Ora observation state")
        body: dict[str, Any] = dict(transform.arrays(actions))
        body["_ora_speed"] = speed
        receipt = self.client.request("actions", body)
        if (
            receipt["status"] == "interrupted"
            and receipt.get("reason") in ("target_unreachable", "observation_unavailable")
            and type(receipt.get("executed_steps")) is int
            and receipt["executed_steps"] == 0
            and not receipt.get("error")
            and receipt.get("action_id") is None
        ):
            return receipt
        if receipt["status"] != "completed":
            raise RuntimeError(receipt.get("error") or receipt.get("reason") or receipt["status"])
        return receipt

    def home(
        self,
        on_tick: Any,
        speed: float = 1.0,
        *,
        if_away: bool = False,
        relax: bool = False,
    ) -> dict[str, Any]:
        if if_away:
            return {"note": "Starting from current X1 pose"}
        raise NotImplementedError("Use KSystem Host for X1 Home")

    def close(self) -> None:
        pass
