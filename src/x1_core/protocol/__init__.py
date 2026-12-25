"""KSystem Manipulation v1 binary MessagePack/WebSocket wire protocol and receipt domain."""

from __future__ import annotations

from x1_core.protocol.channels import (
    ControlChannel,
    DirectControlPair,
    StateFeed,
    StateSnapshot,
    read_credentials_over_ssh,
)
from x1_core.protocol.native import DispatchRejected, Native, check_idle
from x1_core.protocol.receipts import (
    PLANNING_ENDS,
    PROTECTION_FLAGS,
    ActionOutcome,
    OperatorStop,
    ProtectionStop,
    TerminalCategory,
    check_operator_stop,
    classify_receipt,
    did_execute,
    is_cancelled_execution,
    is_planning_not_executed,
    is_stationary,
    validate_dual_arm_resources,
    verify_correlated_result,
)
from x1_core.protocol.wire import MAX_DEPTH, MAX_MESSAGE_BYTES, WS, mp_pack, mp_unpack

__all__ = [
    "ActionOutcome",
    "ControlChannel",
    "DirectControlPair",
    "DispatchRejected",
    "MAX_DEPTH",
    "MAX_MESSAGE_BYTES",
    "Native",
    "OperatorStop",
    "PLANNING_ENDS",
    "PROTECTION_FLAGS",
    "ProtectionStop",
    "StateFeed",
    "StateSnapshot",
    "TerminalCategory",
    "WS",
    "check_idle",
    "check_operator_stop",
    "classify_receipt",
    "did_execute",
    "is_cancelled_execution",
    "is_planning_not_executed",
    "is_stationary",
    "mp_pack",
    "mp_unpack",
    "read_credentials_over_ssh",
    "validate_dual_arm_resources",
    "verify_correlated_result",
]
