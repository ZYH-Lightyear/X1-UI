"""Read-only, bounded X1 execution receipt summaries for the local Ora Playground."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from typing import Any

from x1_core.protocol.receipts import PROTECTION_FLAGS, is_planning_not_executed
from x1_core.services import load_services_config


ENV_EXECUTION_LOG = "X1_EXECUTION_LOG"
ARMS = {"left_arm": "左臂", "right_arm": "右臂", "body": "躯干"}


def resolve_default_execution_log() -> Path:
    override = os.environ.get(ENV_EXECUTION_LOG, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return load_services_config().resolve_data_subdir(
        "roboapi", "runtime", "execution", "execution.jsonl"
    )


def errors(meters: Any, radians: Any) -> str:
    parts: list[str] = []
    if not isinstance(meters, bool) and isinstance(meters, (float, int)) and math.isfinite(meters):
        parts.append(f"{meters * 1000:.1f} mm")
    if not isinstance(radians, bool) and isinstance(radians, (float, int)) and math.isfinite(radians):
        parts.append(f"{math.degrees(radians):.1f}°")
    return " · ".join(parts)


def describe(row: Mapping[str, Any]) -> tuple[str, str] | None:
    if row.get("event") == "not_executed" and row.get("reason") == "observation_unavailable":
        return (
            "observation_unavailable",
            "观测暂不可用 · 未执行 · " + str(row.get("detail", ""))[:110],
        )
    result = (row.get("result") or {}).get("result")
    if not result:
        return None
    code = str(result["code"])
    if code == "target_unreachable":
        error = str(result.get("error", ""))
        reason = "IK 不可达"
        if "terminal rotation tolerance" in error:
            reason += " · 姿态超差"
        elif "terminal position tolerance" in error:
            reason += " · 位置超差"
        metrics = {
            m.get("name"): m.get("value")
            for m in (result.get("planning") or {}).get("metrics", [])
        }
        delta = errors(
            metrics.get("terminal_position_error_m"),
            metrics.get("terminal_rotation_error_rad"),
        )
        not_exec = "未执行" if is_planning_not_executed(result) else ""
        return code, " · ".join(filter(None, [reason, delta, not_exec]))
    if result.get("status") != 0 or code != "none":
        return code, "KSystem · " + str(result.get("stage", ""))[:48]
    residual: list[str] = []
    for r in result["resources"]:
        name = ARMS.get(r["resource"], "关节")
        if any(r.get(k) for k in PROTECTION_FLAGS) or r.get("status") != 0:
            return str(r["terminal_reason"]), f"{name} · KSystem 反馈"
        if r.get("terminal_reason") == "best_effort_settled":
            delta = errors(
                r.get("position_error_m"),
                (r.get("tcp") or {}).get("target_error", {}).get("orientation_rad"),
            )
            residual.append(f"{name} {delta}")
    if residual:
        return "best_effort_settled", "已执行 · 末端有偏差 · " + " / ".join(residual)
    return "none", "轨迹执行完成"


@lru_cache(maxsize=1)
def _tail(path: Path, inode: int, size: int, mtime_ns: int) -> list[dict[str, Any]]:
    start = max(0, size - 2 * 1024 * 1024)
    with path.open("rb") as f:
        f.seek(start)
        lines = f.read(size - start).split(b"\n")
    events: list[dict[str, Any]] = []
    for line in reversed(lines[int(bool(start)) : -1]):
        try:
            row = json.loads(line)
            info = describe(row)
            if not info or not math.isfinite(row["time_unix"]):
                continue
            code, message = info
            action = str((row.get("result") or {}).get("action_id", ""))
            events.append(
                {
                    "time": row["time_unix"],
                    "action": action if action.isdecimal() else "",
                    "code": code[:64],
                    "message": message,
                }
            )
        except (ValueError, KeyError, AttributeError, TypeError, OverflowError):
            continue
        if len(events) == 80:
            break
    return events


def recent(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else resolve_default_execution_log()
    try:
        stat = target.stat()
        return {"events": _tail(target, stat.st_ino, stat.st_size, stat.st_mtime_ns)}
    except OSError:
        return {"events": [], "unavailable": True}
