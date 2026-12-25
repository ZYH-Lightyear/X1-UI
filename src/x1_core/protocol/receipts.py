"""Unified KSystem action receipt classification and terminal reason semantics.

Consolidates receipt handling across RoboAPI (`task_receipts.py`), Riemann
(`did_execute`, `OperatorStop`), and NativeRUA protective-stop detection into
typed, pure-function classifiers with zero I/O.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
import json
from typing import Any


# Only these correlated, terminal, pre-execution outcomes prove zero rows executed.
PLANNING_ENDS: frozenset[tuple[int, str, str, str]] = frozenset(
    {
        (1, "terminal_validation", "target_unreachable", "failed"),
        (1, "stability_validation", "stability_violation", "failed"),
        (2, "planning", "cancelled", "cancelled"),
    }
)

PROTECTION_FLAGS: tuple[str, ...] = (
    "stopped_by_force",
    "contact_detected",
    "current_limit_reached",
)


class TerminalCategory(str, Enum):
    COMPLETED = "completed"
    BEST_EFFORT_SETTLED = "best_effort_settled"
    FORCE_STOP_SETTLED = "force_stop_settled"
    PROTECTIVE_STOP = "protective_stop"
    PLANNING_REJECTED = "planning_rejected"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    UNKNOWN = "unknown"


class ProtectionStop(RuntimeError):
    """A native resource protective stop interrupted the current action."""


class OperatorStop(RuntimeError):
    """KSystem reported active operator hold or cancellation."""


@dataclass(frozen=True)
class ActionOutcome:
    category: TerminalCategory
    action_id: str | None
    server_boot_id: str | None
    executed: bool | None
    ok: bool
    target_reached: bool | None
    settled_with_residual: tuple[str, ...]
    force_contacts: tuple[str, ...]
    protection_resources: tuple[str, ...]
    reason: str
    raw_result: dict[str, Any]


def check_operator_stop(status: Mapping[str, Any]) -> None:
    """Raise ``OperatorStop`` if KSystem status indicates hold or cancel."""
    if status.get("hold_requested") or status.get("cancel_requested"):
        raise OperatorStop("KSystem hold/cancel")


def is_planning_not_executed(result: Mapping[str, Any]) -> bool:
    """Return True iff the correlated receipt proves planning failed before any motion."""
    key = (
        result.get("status"),
        result.get("stage"),
        result.get("code"),
        result.get("terminal_reason"),
    )
    return (
        type(result.get("status")) is int
        and key in PLANNING_ENDS
        and result.get("execution_ids") == []
        and result.get("execution_lineage_truncated") is False
        and result.get("resources") == []
    )


def verify_correlated_result(
    accepted_action_id: str | None,
    expected_boot_id: str,
    final_envelope: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify action_id and server_boot_id correlation on a Native write envelope."""
    result = final_envelope.get("result")
    if (
        not isinstance(result, Mapping)
        or accepted_action_id is None
        or final_envelope.get("action_id") != accepted_action_id
        or result.get("action_id") != accepted_action_id
        or final_envelope.get("server_boot_id") != expected_boot_id
    ):
        raise RuntimeError("Uncorrelated task result")
    return dict(result)


def is_cancelled_execution(result: Mapping[str, Any], *, requested: bool = False) -> bool:
    """Return True iff a correlated execution receipt ended via clean cancellation."""
    return (
        (requested or result.get("stage") == "execution")
        and type(result.get("status")) is int
        and result.get("status") == 2
        and result.get("code") == result.get("terminal_reason") == "cancelled"
        and bool(result.get("execution_ids"))
        and all(
            r.get("status") in (0, 2)
            and r.get("code") in ("none", "cancelled")
            and not any(r.get(k) for k in PROTECTION_FLAGS)
            for r in result.get("resources", [])
        )
    )


def did_execute(
    request_packet: Mapping[str, Any] | None,
    result: Mapping[str, Any],
) -> bool | None:
    """Determine whether the controller executed physical motion or jaw actuation.

    KSystem ``SetGripperReq`` actions complete without generating trajectory
    ``execution_ids``, so resource completion / actual_position is inspected.
    """
    if request_packet is not None and "SetGripperReq" in request_packet:
        if result.get("stage") == "completed" and result.get("status") == 0:
            return True
        if any(
            r.get("actual_position") is not None and r.get("stage") == "completed"
            for r in result.get("resources", [])
        ):
            return True
        if is_planning_not_executed(result):
            return False
        return None
    if "execution_ids" in result:
        return bool(result["execution_ids"])
    return None


def is_stationary(
    status: Mapping[str, Any],
    info: Mapping[str, Any],
    *,
    expected_motor_count: int = 21,
    expected_arm_count: int = 2,
) -> bool:
    """Return True iff telemetry proves the controller and all arms are settled & stationary."""
    arms = info.get("arms", [])
    valid = info.get("motor_angles_valid", [])
    return (
        status.get("controller_available") is True
        and status.get("actions") == []
        and status.get("total_actions") == 0
        and status.get("actions_truncated") is False
        and status.get("cancel_requested") is False
        and info.get("sensor_stale") is False
        and info.get("controller_running") is False
        and len(valid) == expected_motor_count
        and all(valid)
        and info.get("controller_finished") is True
        and len(arms) == expected_arm_count
        and all(
            a.get("running") is False
            and a.get("finished") is True
            and a.get("servo_active") is False
            and a.get("servo_braking") is False
            for a in arms
        )
    )


def validate_dual_arm_resources(
    result: Mapping[str, Any],
    log: Callable[[dict[str, Any]], None] | None = None,
) -> list[str]:
    """Validate dual-arm resource completion feedback, raising ``ProtectionStop`` on faults.

    Returns the list of arm names that terminated cleanly under ``force_stop_settled``.
    """
    arms: dict[str, Mapping[str, Any]] = {}
    resources = result.get("resources", [])
    force_settled = result.get("completion_policy") == "force_stop_settled" and all(
        r.get("stage") == "completed"
        and r.get("status") == 0
        and r.get("code", "none") == "none"
        and not r.get("error")
        for r in [result, *resources]
    )
    contacts: list[str] = []
    for r in resources:
        name = r.get("resource")
        if any(r.get(k) for k in PROTECTION_FLAGS):
            if (
                force_settled
                and name in ("left_arm", "right_arm")
                and r.get("stopped_by_force")
                and r.get("terminal_reason") == "force_threshold_reached"
                and not r.get("contact_detected")
                and not r.get("current_limit_reached")
            ):
                contacts.append(name)
            else:
                raise ProtectionStop(
                    f"Native resource protection stop: {name} / {r.get('terminal_reason')}"
                )
        if name in ("left_arm", "right_arm"):
            if name in arms:
                raise RuntimeError("Duplicate arm completion feedback")
            arms[name] = r
    if len(arms) != 2:
        raise RuntimeError("Native result missing arm completion feedback")
    for name, r in arms.items():
        if name in contacts:
            continue
        settled_residual = (
            r.get("terminal_reason") == "best_effort_settled"
            and r.get("tcp", {}).get("settled") is True
        )
        if (
            r.get("status") != 0
            or r.get("stage") != "completed"
            or not (r.get("target_reached") or settled_residual)
        ):
            keys = ("resource", "status", "code", "stage", "terminal_reason", *PROTECTION_FLAGS)
            summary = {k: r.get(k) for k in keys}
            raise RuntimeError("Native arm interrupted: " + json.dumps(summary))
        if settled_residual and log is not None:
            log(
                {
                    "event": "native_settled_with_residual",
                    "resource": name,
                    "target_reached": r.get("target_reached"),
                    "position_error_m": r.get("position_error_m"),
                    "tcp_target_error": r.get("tcp", {}).get("target_error"),
                }
            )
    return contacts


def classify_receipt(
    result_or_envelope: Mapping[str, Any],
    *,
    request_packet: Mapping[str, Any] | None = None,
    cancel_requested: bool = False,
) -> ActionOutcome:
    """Classify a KSystem action receipt or ``Native.request`` envelope into ``ActionOutcome``."""
    if "result" in result_or_envelope and isinstance(result_or_envelope.get("result"), Mapping):
        raw_result = dict(result_or_envelope["result"])
        action_id = result_or_envelope.get("action_id") or raw_result.get("action_id")
        boot_id = result_or_envelope.get("server_boot_id")
    else:
        raw_result = dict(result_or_envelope)
        action_id = raw_result.get("action_id")
        boot_id = raw_result.get("server_boot_id")

    resources = list(raw_result.get("resources", []))
    executed = did_execute(request_packet, raw_result)
    targets = [r["target_reached"] for r in resources if r.get("target_reached") is not None]
    target_reached = all(targets) if targets else None

    if is_planning_not_executed(raw_result):
        reason = str(raw_result.get("code") or raw_result.get("terminal_reason") or "planning_rejected")
        return ActionOutcome(
            category=TerminalCategory.PLANNING_REJECTED,
            action_id=action_id,
            server_boot_id=boot_id,
            executed=False,
            ok=False,
            target_reached=False,
            settled_with_residual=(),
            force_contacts=(),
            protection_resources=(),
            reason=reason,
            raw_result=raw_result,
        )

    force_settled = raw_result.get("completion_policy") == "force_stop_settled" and all(
        r.get("stage") == "completed"
        and r.get("status") == 0
        and r.get("code", "none") == "none"
        and not r.get("error")
        for r in [raw_result, *resources]
    )
    force_contacts: list[str] = []
    protection_resources: list[str] = []
    protection_reasons: list[str] = []
    settled_residuals: list[str] = []

    for r in resources:
        res_name = str(r.get("resource") or "unknown")
        if any(r.get(flag) for flag in PROTECTION_FLAGS):
            if (
                force_settled
                and res_name in ("left_arm", "right_arm")
                and r.get("stopped_by_force")
                and r.get("terminal_reason") == "force_threshold_reached"
                and not r.get("contact_detected")
                and not r.get("current_limit_reached")
            ):
                force_contacts.append(res_name)
            else:
                protection_resources.append(res_name)
                protection_reasons.append(str(r.get("terminal_reason") or "protective_stop"))
        if (
            r.get("terminal_reason") == "best_effort_settled"
            and isinstance(r.get("tcp"), Mapping)
            and r["tcp"].get("settled") is True
            and not r.get("target_reached")
        ):
            settled_residuals.append(res_name)

    if protection_resources:
        return ActionOutcome(
            category=TerminalCategory.PROTECTIVE_STOP,
            action_id=action_id,
            server_boot_id=boot_id,
            executed=True if executed is None else executed,
            ok=False,
            target_reached=False if target_reached is None else target_reached,
            settled_with_residual=tuple(settled_residuals),
            force_contacts=tuple(force_contacts),
            protection_resources=tuple(protection_resources),
            reason=protection_reasons[0],
            raw_result=raw_result,
        )

    if force_contacts:
        return ActionOutcome(
            category=TerminalCategory.FORCE_STOP_SETTLED,
            action_id=action_id,
            server_boot_id=boot_id,
            executed=True if executed is None else executed,
            ok=False,
            target_reached=False if target_reached is None else target_reached,
            settled_with_residual=tuple(settled_residuals),
            force_contacts=tuple(force_contacts),
            protection_resources=(),
            reason="force_threshold_reached",
            raw_result=raw_result,
        )

    if is_cancelled_execution(raw_result, requested=cancel_requested):
        return ActionOutcome(
            category=TerminalCategory.CANCELLED,
            action_id=action_id,
            server_boot_id=boot_id,
            executed=True,
            ok=False,
            target_reached=target_reached,
            settled_with_residual=tuple(settled_residuals),
            force_contacts=tuple(force_contacts),
            protection_resources=(),
            reason="cancelled",
            raw_result=raw_result,
        )

    status = raw_result.get("status")
    stage = raw_result.get("stage")
    resources_ok = all(r.get("status", 0) == 0 for r in resources)

    if status == 0 and (stage in ("completed", None)) and resources_ok:
        # Check if any arm resource completed without reaching target and without settled flag
        unreached_interrupt = any(
            r.get("resource") in ("left_arm", "right_arm")
            and r.get("resource") not in force_contacts
            and r.get("target_reached") is False
            and not (
                r.get("terminal_reason") == "best_effort_settled"
                and isinstance(r.get("tcp"), Mapping)
                and r["tcp"].get("settled") is True
            )
            for r in resources
        )
        if unreached_interrupt:
            return ActionOutcome(
                category=TerminalCategory.UNKNOWN,
                action_id=action_id,
                server_boot_id=boot_id,
                executed=executed,
                ok=False,
                target_reached=False,
                settled_with_residual=tuple(settled_residuals),
                force_contacts=tuple(force_contacts),
                protection_resources=(),
                reason="arm_target_not_reached",
                raw_result=raw_result,
            )
        cat = (
            TerminalCategory.BEST_EFFORT_SETTLED
            if settled_residuals
            else TerminalCategory.COMPLETED
        )
        return ActionOutcome(
            category=cat,
            action_id=action_id,
            server_boot_id=boot_id,
            executed=True if executed is None else executed,
            ok=True,
            target_reached=target_reached,
            settled_with_residual=tuple(settled_residuals),
            force_contacts=tuple(force_contacts),
            protection_resources=(),
            reason=str(raw_result.get("terminal_reason") or "ok"),
            raw_result=raw_result,
        )

    if executed is False:
        return ActionOutcome(
            category=TerminalCategory.REJECTED,
            action_id=action_id,
            server_boot_id=boot_id,
            executed=False,
            ok=False,
            target_reached=False,
            settled_with_residual=(),
            force_contacts=(),
            protection_resources=(),
            reason=str(raw_result.get("code") or raw_result.get("terminal_reason") or "rejected"),
            raw_result=raw_result,
        )

    return ActionOutcome(
        category=TerminalCategory.UNKNOWN,
        action_id=action_id,
        server_boot_id=boot_id,
        executed=executed,
        ok=False,
        target_reached=target_reached,
        settled_with_residual=tuple(settled_residuals),
        force_contacts=tuple(force_contacts),
        protection_resources=(),
        reason=str(raw_result.get("code") or raw_result.get("stage") or "unknown"),
        raw_result=raw_result,
    )
