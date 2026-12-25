"""Classification of KSystem feedback. No I/O or controller sessions."""

import json

# Only these correlated, terminal, pre-execution outcomes prove zero rows.
PLANNING_ENDS = {
    (1, "terminal_validation", "target_unreachable", "failed"),
    (1, "stability_validation", "stability_violation", "failed"),
    (2, "planning", "cancelled", "cancelled"),
}
PROTECTION_FLAGS = ("stopped_by_force", "contact_detected", "current_limit_reached")


class ProtectionStop(RuntimeError):
    """A native protection stop interrupts the current action block."""


def not_executed(result):
    key = tuple(result.get(k) for k in ("status", "stage", "code", "terminal_reason"))
    return (
        type(result.get("status")) is int
        and key in PLANNING_ENDS
        and result.get("execution_ids") == []
        and result.get("execution_lineage_truncated") is False
        and result.get("resources") == []
    )


def verify_result(flight, final):
    result = final["result"]
    if (
        flight.accepted is None
        or final.get("action_id") != flight.accepted
        or result.get("action_id") != flight.accepted
        or final.get("server_boot_id") != flight.boot
    ):
        raise RuntimeError("Uncorrelated task result")
    return result


def cancelled_execution(result, *, requested=False):
    """A correlated terminal cancellation can come from another KSystem client."""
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


def stationary(status, info):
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
        and len(valid) == 21
        and all(valid)
        and info.get("controller_finished") is True
        and len(arms) == 2
        and all(
            a.get("running") is False
            and a.get("finished") is True
            and a.get("servo_active") is False
            and a.get("servo_braking") is False
            for a in arms
        )
    )


def validate_resources(result, log):
    arms = {}
    resources = result.get("resources", [])
    force_settled = (
        result.get("completion_policy") == "force_stop_settled"
        and all(r.get("stage") == "completed" and r.get("status") == 0
                and r.get("code", "none") == "none" and not r.get("error")
                for r in [result, *resources])
    )
    contacts = []
    for r in resources:
        name = r.get("resource")
        if any(r.get(k) for k in PROTECTION_FLAGS):
            if (force_settled and name in ("left_arm", "right_arm")
                    and r.get("stopped_by_force") and r.get("terminal_reason") == "force_threshold_reached"
                    and not r.get("contact_detected") and not r.get("current_limit_reached")):
                contacts.append(name)
            else:
                raise ProtectionStop(f"Native resource protection stop: {name} / {r.get('terminal_reason')}")
        if name in ("left_arm", "right_arm"):
            if name in arms:
                raise RuntimeError("Duplicate arm completion feedback")
            arms[name] = r
    if len(arms) != 2:
        raise RuntimeError("Native result missing arm completion feedback")
    for name, r in arms.items():
        if name in contacts:
            continue
        # A completed settled trajectory can retain pose error. It has
        # consumed its references; return measured state to the next policy
        # round instead of inventing an exact-position completion contract.
        settled_residual = (
            r.get("terminal_reason") == "best_effort_settled" and r.get("tcp", {}).get("settled") is True
        )
        if (
            r.get("status") != 0
            or r.get("stage") != "completed"
            or not (r.get("target_reached") or settled_residual)
        ):
            keys = ("resource", "status", "code", "stage", "terminal_reason", *PROTECTION_FLAGS)
            summary = {k: r.get(k) for k in keys}
            raise RuntimeError("Native arm interrupted: " + json.dumps(summary))
        if settled_residual:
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
