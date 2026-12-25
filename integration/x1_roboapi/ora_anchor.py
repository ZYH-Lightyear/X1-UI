"""Ora observation ownership and playback speed on the KSystem transport."""
from backend import NotReady


def check_anchor(anchor, key, data):
    # The server consumes this capture once. Stop, another command or another
    # capture revokes it. Never rebase a relative action on a later observation.
    if anchor != (key, data["server_boot_id"]):
        raise NotReady("Ora observation superseded; capture again")


def apply_ora_timing(chunk, config, speed):
    # StationServer validates speed. Direct callers use the same protocol range.
    if not 0.25 <= speed <= 1.0:
        raise ValueError("playback speed must be between 0.25 and 1.0")
    req = chunk["native_request"]["DualFollowXquatTrajectoryReq"]
    dt = 1 / (config["control_hz"] * speed)
    req["segment_durations_s"] = [5 * dt] + [dt] * (chunk["rows"] - 1)
    for name in ("linear_velocity_mps", "angular_velocity_rad_s"):
        req[name] = config[name] * speed
