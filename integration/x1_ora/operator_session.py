"""X1 adapter for Ora's StationServer. Task lifecycle is owned by Ora."""
import base64
import json
import logging
import time
import urllib.error
import urllib.request

import numpy as np

import bridge as b


class Client:
    def __init__(self, port=18766):
        self.base = f"http://127.0.0.1:{int(port)}/v1/"

    def request(self, route, data=None):
        req = urllib.request.Request(self.base + route,
            data=None if data is None else json.dumps(data, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        # Pilot._capture waits 15 s for a live observation. Retry only this GET,
        # never the execute that may already have completed before the capture.
        capture = route == "ora/observation" and data is None
        started = time.monotonic()
        timeout = 100 if route == "actions" else 5
        waiting = False
        while True:
            try:
                with opener.open(req, timeout=timeout) as response:
                    result = json.load(response)
                if waiting:
                    logging.info("X1 observation recovered after %.2fs", time.monotonic()-started)
                return result
            except urllib.error.HTTPError as exc:
                with exc:
                    reason = str(json.load(exc).get("error"))
                remaining = 15 - (time.monotonic() - started)
                transient = reason.startswith(("Camera capture estimates too far apart (",
                                               "Stale camera ", "Waiting for camera ")) or reason == "Controller state is stale"
                if not (capture and exc.code == 409 and transient and remaining > 0.1):
                    raise RuntimeError(f"X1 HTTP {exc.code}: {reason}") from exc
                if not waiting:
                    logging.warning("Waiting for fresh X1 observation: %s", reason)
                    waiting = True
                time.sleep(0.1)
                timeout = min(5, remaining - 0.1)


class X1Station:
    name = "KSystem X1"

    def __init__(self, client=None):
        self.client = client or Client()
        self.frames = json.loads((b.HERE/"frames.json").read_text())
        self.sample = None

    def describe(self):
        return dict(state_dim=20, shapes=b.SHAPES, hardware_lease=True, rig="X1",
                    backgrounds=[], catalog=[], variants=[], preset="real",
                    presets={"real": b.PRESETS["real"]})

    @staticmethod
    def images(obs):
        return b.station_images([base64.b64decode(obs["camera_"+k].split(",")[-1])
                                 for k in b.KEYS])

    def views(self):
        return self.images(self.client.request("observation"))

    def joints(self):
        info = self.client.request("diagnostics")["robot_info"]
        return np.array([q for arm in info["arms"] for q in arm["qpos"]], dtype=np.float32)

    def capture(self):
        self.sample = None
        snap = self.client.request("ora/observation")
        transform = b.Anchor(snap["robot_info"], self.frames)
        self.sample = (snap["anchor"], transform)
        return dict(images=self.images(snap["observation"]), state=transform.state,
                    q=np.concatenate([arm["qpos"] for arm in snap["robot_info"]["arms"]]))

    def execute(self, actions, anchor, on_tick, speed=1.0):
        # The relative pose must use the measurement that produced this chunk.
        key, transform = self.sample
        self.sample = None
        if anchor is not None and not np.array_equal(anchor, transform.state):
            raise ValueError("Mismatched Ora observation anchor")
        body = transform.arrays(actions)
        body["_ora_anchor"] = key
        body["_ora_speed"] = speed
        receipt = self.client.request("actions", body)
        # Return a verified zero-step result so Pilot observes again. Never
        # repeat a POST or substitute a new anchor for the old action.
        if (receipt["status"] == "interrupted"
                and receipt.get("reason") in ("target_unreachable", "observation_unavailable")
                and type(receipt.get("executed_steps")) is int and receipt["executed_steps"] == 0
                and not receipt.get("error") and receipt.get("action_id") is None):
            return receipt
        if receipt["status"] != "completed":
            raise RuntimeError(receipt.get("error") or receipt.get("reason") or receipt["status"])
        return receipt

    def home(self, on_tick, speed=1.0, *, if_away=False, relax=False):
        # Ora asks for YAM Home before the first instruction. X1 starts from
        # its measured pose. No X1 whole-body command is bound to YAM Home.
        if if_away:
            return {"note": "Starting from current X1 pose"}
        raise NotImplementedError("Use KSystem Host for X1 Home")

    def close(self):
        pass
