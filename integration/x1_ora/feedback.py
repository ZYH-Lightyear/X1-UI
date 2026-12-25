"""Read-only, bounded X1 feedback for the local Playground."""
from functools import lru_cache
import json
import math
import os
from pathlib import Path

from bridge import ROOT
from task_receipts import not_executed, PROTECTION_FLAGS

LOG = Path(os.getenv("X1_EXECUTION_LOG", ROOT / "work/roboapi-eval-20261215/execution/execution.jsonl"))
ARMS = {"left_arm": "左臂", "right_arm": "右臂", "body": "躯干"}


def errors(meters, radians):
    parts = []
    if isinstance(meters, (float, int)) and math.isfinite(meters):
        parts.append(f"{meters * 1000:.1f} mm")
    if isinstance(radians, (float, int)) and math.isfinite(radians):
        parts.append(f"{math.degrees(radians):.1f}°")
    return " · ".join(parts)


def describe(row):
    if row.get("event") == "not_executed" and row.get("reason") == "observation_unavailable":
        return "observation_unavailable", "观测暂不可用 · 未执行 · " + row.get("detail", "")[:110]
    # Use the correlated native result once. Skip duplicate not_executed and
    # native_settled_with_residual records written immediately afterwards.
    result = row.get("result", {}).get("result")
    if not result:
        return None
    code = result["code"]
    if code == "target_unreachable":
        error = result.get("error", "")
        reason = "IK 不可达"
        if "terminal rotation tolerance" in error:
            reason += " · 姿态超差"
        elif "terminal position tolerance" in error:
            reason += " · 位置超差"
        metrics = {m.get("name"): m.get("value") for m in
                   (result.get("planning") or {}).get("metrics", [])}
        delta = errors(metrics.get("terminal_position_error_m"), metrics.get("terminal_rotation_error_rad"))
        return code, " · ".join(filter(None, [reason, delta, "未执行" if not_executed(result) else ""]))
    if result.get("status") != 0 or code != "none":
        return code, "KSystem · " + str(result.get("stage", ""))[:48]
    residual = []
    for r in result["resources"]:
        name = ARMS.get(r["resource"], "关节")
        if any(r.get(k) for k in PROTECTION_FLAGS) or r.get("status") != 0:
            return r["terminal_reason"], f"{name} · KSystem 反馈"
        if r.get("terminal_reason") == "best_effort_settled":
            delta = errors(r.get("position_error_m"), r.get("tcp", {}).get("target_error", {}).get("orientation_rad"))
            residual.append(f"{name} {delta}")
    if residual:
        return "best_effort_settled", "已执行 · 末端有偏差 · " + " / ".join(residual)
    return "none", "轨迹执行完成"


@lru_cache(maxsize=1)
def _tail(path, inode, size, mtime_ns):
    start = max(0, size - 2 * 1024 * 1024)
    with path.open("rb") as f:
        f.seek(start)
        lines = f.read(size - start).split(b"\n")
    events = []
    for line in reversed(lines[int(bool(start)):-1]):
        try:
            row = json.loads(line)
            info = describe(row)
            if not info or not math.isfinite(row["time_unix"]):
                continue
            code, message = info
            action = str(row.get("result", {}).get("action_id", ""))
            events.append(dict(time=row["time_unix"], action=action if action.isdecimal() else "",
                               code=code[:64], message=message))
        except (ValueError, KeyError, AttributeError, TypeError, OverflowError):
            continue
        if len(events) == 80:
            break
    return events


def recent(path=LOG):
    try:
        stat = path.stat()
        return {"events": _tail(path, stat.st_ino, stat.st_size, stat.st_mtime_ns)}
    except OSError:
        return {"events": [], "unavailable": True}
