"""Step RPC dispatcher shared by live H20 episodes and local MuJoCo simulation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from x1_core.protocol.receipts import OperatorStop


_STOP_KEYWORDS = ("cancel", "hold_requested", "emergency_stop")


def dispatch_step_rpc(
    robot: Any,
    call: Mapping[str, Any],
    live: bool = False,
    log: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Dispatch one ``x1_rpc`` step request (``observe``, ``goto``, ``gripper``)."""
    op = call["op"]
    if op == "observe":
        return {}
    if not live:
        raise RuntimeError("Read-only session cannot dispatch motion")
    arm = call["arm"]
    if log is not None:
        log(command=dict(call))
    if op == "goto":
        pitch, yaw, roll = call["angles"]
        reply = robot.goto(
            arm,
            call["xyz"],
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            grip=call.get("grip"),
        )
    elif op == "gripper":
        reply = robot.gripper(arm, call["opening"])
    else:
        raise ValueError(f"Unknown X1 operation: {op!r}")

    if log is not None:
        log(action={"id": call["id"], **vars(reply)})

    receipt = getattr(reply, "receipt", None)
    result = receipt.get("result", {}) if isinstance(receipt, Mapping) else {}
    for item in (result, *result.get("resources", [])):
        if not isinstance(item, Mapping):
            continue
        for key in ("terminal_reason", "stage", "code"):
            text = str(item.get(key, "")).lower()
            if any(word in text for word in _STOP_KEYWORDS):
                raise OperatorStop("Controller stopped the action")

    return {
        "ok": reply.ok,
        "reached": reply.reached,
        "executed": reply.executed,
    }


__all__ = [
    "OperatorStop",
    "dispatch_step_rpc",
]
