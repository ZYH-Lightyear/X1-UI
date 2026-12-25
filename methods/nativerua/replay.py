"""Offline NativeRUA smoke and X1 action previews from saved observations.

Self-contained on ``x1_core.backend`` and ``x1_core.services`` with zero imports
from ``methods.riemann`` or ``integration``.
"""

from __future__ import annotations

import argparse
import ast
import base64
from collections import deque
from collections.abc import Callable, Mapping, Sequence
import io
import json
import os
from pathlib import Path
import time
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
from scipy import ndimage

from x1_core.backend import X1RobotBackend
from x1_core.kinematics.grippers import ARM_NAMES
from x1_core.profile import ENV_ROBOT, RobotProfile, load_profile
from x1_core.services import load_services_config


MODEL = "NativeRUA-9B-RoboDojo"
BASELINE_MODEL = "Riemann-RUA-27B"
CAMS = ("head", "left_wrist", "right_wrist")
ENV_REPLAY_RUN = "X1_NATIVERUA_REPLAY_RUN"

SYSTEM = """You are NativeRUA controlling X1 with KSystem. Use one named tool per turn.
Use the latest images and measured state to work on the task. Previous outcomes are history.
Coordinates are metres in a world frame at the base: +x right, +y forward, +z up.
The table height is unknown. The head view has depth. Wrist RGB helps inspect alignment.
Head coordinates are original pixels, x=0..447, y=0..251 from top left. Use the grid labels.
The color-region list contains pixel hints only. Identify objects from the pictures.
Use measure on relevant objects before approaching. Check the reported RGB
and green ring in the returned crop against your intended object. Each measurement is a
visible surface point, not a complete object or a grasp pose. A grasp needs aligned jaws.
goto translates the selected hand's nominal grasp point and holds orientation.
Only use goto_pose to change orientation. Angles are degrees, [pitch,yaw,roll].
Pitch 90 points down. Yaw 0 at pitch 0 points forward. Torso is fixed.
Use finish when done, partially complete, or stuck. Never output Python or shell code."""


def tool(
    name: str,
    description: str,
    fields: Mapping[str, Any],
    required: Sequence[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": dict(fields),
                "required": list(required),
                "additionalProperties": False,
            },
        },
    }


NUM = {"type": "number"}
ARM = {"type": "string", "enum": list(ARM_NAMES)}
PIXEL = {"x": {"type": "integer"}, "y": {"type": "integer"}}
FINISH = tool(
    "finish",
    "End this task and report the actual outcome.",
    {
        "status": {"type": "string", "enum": ["done", "keep_partial", "stuck"]},
        "summary": {"type": "string"},
    },
    ["status", "summary"],
)
TOOLS = [
    tool(
        "look",
        "Enlarge a head image region around a pixel. Labels stay in original pixels.",
        PIXEL,
        ["x", "y"],
    ),
    tool(
        "measure",
        "Read head depth at pixel (x,y). Optional region=true uses a color region centroid.",
        {**PIXEL, "region": {"type": "boolean"}},
        ["x", "y"],
    ),
    tool(
        "goto",
        "Translate to absolute world x,y,z in metres. Keep current orientation and opening.",
        {"arm": ARM, "x": NUM, "y": NUM, "z": NUM},
        ["arm", "x", "y", "z"],
    ),
    tool(
        "goto_pose",
        "Change orientation and move to absolute world x,y,z. Angles in degrees.",
        {
            "arm": ARM,
            **{k: NUM for k in ("x", "y", "z", "pitch", "yaw", "roll")},
        },
        ["arm", "x", "y", "z", "pitch", "yaw", "roll"],
    ),
    tool(
        "gripper",
        "Open or close the specified gripper.",
        {"arm": ARM, "opening": {"type": "string", "enum": ["open", "close"]}},
        ["arm", "opening"],
    ),
    FINISH,
]
MOTIONS = {"goto", "goto_pose", "gripper"}


def stream_calls(
    url: str,
    body: Mapping[str, Any],
    emit: Callable[[dict[str, Any]], None],
    *,
    timeout_s: float = 300.0,
) -> list[dict[str, Any]]:
    payload = dict(body, stream=True, stream_options={"include_usage": True})
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    calls: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    first: float | None = None
    reason = ""
    text = ""
    finish: str | None = None
    started = time.perf_counter()

    with urlopen(req, timeout=timeout_s) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            chunk = json.loads(raw)
            if chunk.get("error"):
                raise RuntimeError(str(chunk["error"]))
            if chunk.get("usage"):
                usage = chunk["usage"]
            for item in chunk.get("choices", []):
                delta = item.get("delta", {})
                finish = item.get("finish_reason") or finish
                bit = delta.get("reasoning") or delta.get("reasoning_content") or ""
                reason += bit
                text += delta.get("content") or ""
                now = time.perf_counter()
                if first is None and (bit or text or delta.get("tool_calls")):
                    first = now
                    emit({"first_delta_s": first - started})
                for tc in delta.get("tool_calls", []):
                    call = calls.setdefault(
                        int(tc.get("index", 0)),
                        {
                            "type": "function",
                            "id": "",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc.get("id"):
                        call["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    call["function"]["name"] += fn.get("name") or ""
                    call["function"]["arguments"] += fn.get("arguments") or ""
        else:
            raise ConnectionError("Incomplete inference stream")

    elapsed = time.perf_counter() - started
    n_tok = usage.get("completion_tokens")
    emit(
        {
            "inference": {
                "seconds": elapsed,
                "first_delta_s": (first - started) if first is not None else None,
                "output_tps": (n_tok / elapsed) if n_tok else None,
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": n_tok,
                "reasoning_tokens": (
                    usage.get("completion_tokens_details") or {}
                ).get("reasoning_tokens"),
                "finish": finish,
                "reasoning": reason,
                "content": text,
            }
        }
    )
    return list(calls.values()) if finish == "tool_calls" else []


def picture(name: str, image: Image.Image) -> list[dict[str, Any]]:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=92)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return [
        {"type": "text", "text": name},
        {
            "image_url": {"url": f"data:image/jpeg;base64,{data}"},
            "type": "image_url",
        },
    ]


def brief_state(robot: X1RobotBackend) -> dict[str, dict[str, Any]]:
    state = robot.state()
    return {
        arm: {
            k: getattr(getattr(state, arm), k)
            for k in ("at", "angles", "opening", "holding")
        }
        for arm in ARM_NAMES
    }


def _otsu_threshold(values_u8: np.ndarray) -> int:
    hist = np.bincount(values_u8.ravel(), minlength=256).astype(float)
    total = float(values_u8.size)
    if total == 0:
        return 0
    sum_all = float(np.dot(np.arange(256, dtype=float), hist))
    weight_bg = 0.0
    sum_bg = 0.0
    best_var = -1.0
    best_t = 0
    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0.0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0.0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_all - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > best_var:
            best_var = var_between
            best_t = t
    return best_t


def image_hints(rgb: np.ndarray) -> list[dict[str, Any]]:
    """Advisory saturation-connected-component regions (pure NumPy + SciPy, no OpenCV requirement)."""
    arr = np.asarray(rgb, dtype=np.uint8)
    cmax = arr.max(axis=2).astype(float)
    cmin = arr.min(axis=2).astype(float)
    sat = np.where(cmax > 0, np.rint((cmax - cmin) * 255.0 / np.maximum(cmax, 1.0)), 0).astype(
        np.uint8
    )
    thresh = _otsu_threshold(sat)
    mask = sat > thresh
    labels, num_labels = ndimage.label(mask)
    if num_labels == 0:
        return []
    areas = np.bincount(labels.ravel())[1:]
    top_ids = np.argsort(-areas)[:8] + 1
    hints: list[dict[str, Any]] = []
    for comp_id in top_ids:
        ys, xs = np.nonzero(labels == comp_id)
        x0, y0 = int(xs.min()), int(ys.min())
        w, h = int(xs.max() - x0 + 1), int(ys.max() - y0 + 1)
        cx, cy = round(float(xs.mean())), round(float(ys.mean()))
        med_rgb = np.median(arr[ys, xs], axis=0).astype(int).tolist()
        hints.append(
            {
                "pixel": [int(cx), int(cy)],
                "box_xywh": [x0, y0, w, h],
                "rgb": med_rgb,
            }
        )
    return hints


def prompt(
    robot: X1RobotBackend,
    task: str,
    history: Sequence[dict[str, Any]],
    crop: Image.Image | None,
    *,
    model: str = MODEL,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Task: {task}\n"
                f"Current measured state: {json.dumps(brief_state(robot))}\n"
                f"Head color regions: {json.dumps(image_hints(robot.image('head')))}"
            ),
        }
    ]
    head_grid = robot.look("head", grid=True, zoom=2)
    assert isinstance(head_grid, Image.Image)
    content += picture("Head 448x252. Grid every 40 pixels.", head_grid)
    for arm in ARM_NAMES:
        wrist_img = robot.look(arm)
        assert isinstance(wrist_img, Image.Image)
        content += picture(f"{arm} wrist RGB", wrist_img)
    if crop is not None:
        content += picture("Head crop; read original pixel labels.", crop)
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Task: {task}"},
            *history,
            {"role": "user", "content": content},
        ],
        "tools": TOOLS,
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "temperature": 0,
        "max_tokens": 2048,
        "chat_template_kwargs": {"enable_thinking": True},
    }


def invoke(
    robot: X1RobotBackend,
    name: str,
    args: Mapping[str, Any],
    *,
    live: bool,
) -> tuple[dict[str, Any], Image.Image | None]:
    if name in ("look", "measure"):
        x, y = int(args["x"]), int(args["y"])
        w, h = robot.images["head"].size
        box = (max(0, x - 80), max(0, y - 60), min(w, x + 80), min(h, y + 60))
        if name == "look":
            patch = robot.look("head", crop=box, zoom=3, grid=True)
            assert isinstance(patch, Image.Image)
            return {"head_crop_xyxy": box}, patch
        target: Any = (
            robot.find("head", at=(x, y))[0]
            if args.get("region")
            else ("head", (x, y))
        )
        point = robot.measure(target)
        u, v = round(float(point.pixel[0])), round(float(point.pixel[1]))
        patch = robot.look(
            "head", marks=[point.pixel], crop=box, zoom=3, grid=True
        )
        assert isinstance(patch, Image.Image)
        return (
            {
                "surface_xyz_m": point.center,
                "pixel": point.pixel,
                "source": point.source,
                "rgb": robot.image("head")[v, u].tolist(),
                "head_crop_xyxy": box,
            },
            patch,
        )
    if name in ("goto", "goto_pose"):
        angles = (
            {k: args[k] for k in ("pitch", "yaw", "roll")}
            if name == "goto_pose"
            else {}
        )
        reply = robot.goto(
            args["arm"],
            [args["x"], args["y"], args["z"]],
            dry_run=not live,
            **angles,
        )
    elif name == "gripper":
        reply = robot.gripper(args["arm"], args["opening"], dry_run=not live)
    else:
        raise ValueError(f"Unknown tool {name}")
    return vars(reply), None


def feedback(name: str, result: Mapping[str, Any]) -> dict[str, Any]:
    if "tool_error" in result:
        if name in MOTIONS:
            return {"outcome": "No motion submitted. Choose a new action."}
        return {"outcome": "No usable observation. Choose another point or view."}
    if name in MOTIONS:
        if "rejected" in result:
            return {"executed": False, "reached": False}
        if "receipt" not in result:
            return {"executed": False, "preview": True}
        return {
            k: result.get(k)
            for k in ("executed", "reached", "opening", "holding")
        }
    return {
        k: result[k]
        for k in ("surface_xyz_m", "pixel", "rgb", "head_crop_xyxy")
        if k in result
    }


def resolve_default_replay_run() -> Path | None:
    override = os.environ.get(ENV_REPLAY_RUN, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    services = load_services_config()
    candidate = services.nativerua_data_dir / "replay_run"
    return candidate if candidate.exists() else None


def sample(
    folder: str | Path,
    *,
    profile: RobotProfile | str | Path | None = None,
) -> X1RobotBackend:
    snap_dir = Path(folder)
    resolved_profile = (
        profile
        if isinstance(profile, RobotProfile)
        else load_profile(
            profile
            if profile is not None
            else os.environ.get(ENV_ROBOT, "x1_311_v3")
        )
    )
    images = {
        k: Image.open(snap_dir / f"{k}.png").convert("RGB") for k in CAMS
    }
    obs = json.loads((snap_dir / "observation.json").read_text(encoding="utf-8"))
    depth_dict: dict[str, Any] | None = None
    npz_path = snap_dir / "head.npz"
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as depth:
            depth_dict = dict(depth)
    return X1RobotBackend(
        resolved_profile,
        live=False,
        sample=(images, obs, depth_dict),
    )


def remember(
    history: deque[dict[str, Any]],
    call: Mapping[str, Any],
    result: Mapping[str, Any],
) -> None:
    history.extend(
        [
            {"role": "assistant", "content": "", "tool_calls": [dict(call)]},
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(result),
            },
        ]
    )


def prior(events: Sequence[Mapping[str, Any]], frame: str) -> deque[dict[str, Any]]:
    history: deque[dict[str, Any]] = deque(maxlen=24)
    call: dict[str, Any] | None = None
    for idx, event in enumerate(events):
        if "tool" in event:
            if str(event["sequence"]) == frame:
                return history
            call = {
                "id": f"call_{idx}",
                "type": "function",
                "function": {
                    "name": event["tool"],
                    "arguments": event["arguments"],
                },
            }
        elif "model_feedback" in event and call is not None:
            remember(history, call, event["model_feedback"])
    raise ValueError(f"No such observation in events: {frame}")


def official(
    robot: X1RobotBackend, task: str, upstream: Path
) -> dict[str, Any]:
    source = upstream / "src/nativerua/adapters/robodojo/xpl/session.py"
    tools = next(
        ast.literal_eval(node.value)
        for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") == "_ROBODOJO_TOOLS"
    )
    parts = sorted((upstream / "prompts/robodojo").glob("*.md"))
    if not parts:
        raise FileNotFoundError("No RoboDojo prompts")
    system = (
        "\n\n".join(
            p.read_text(encoding="utf-8").strip()
            for p in parts
            if "." not in p.stem
        )
        + "\n"
    )
    lines = [
        "# Task card",
        "",
        f"Instruction (from the benchmark; it is authoritative): {task!r}",
        'Start pose of each arm (the evaluator\'s "origin"; robot.home() returns to it):',
    ]
    for arm, s in brief_state(robot).items():
        xyz = ", ".join(f"{v:.3f}" for v in s["at"])
        p, y, r = s["angles"]
        lines.append(
            f"- {arm}: grasp point ({xyz}), pitch {p:.0f} yaw {y:.0f} roll {r:.0f}, gripper {s['opening']:.2f}"
        )
    lines.append(
        f"Pictures 1-3 below: {', '.join(CAMS)} at the start (native resolution); they stay in the conversation."
    )
    content: list[dict[str, Any]] = [
        {"type": "text", "text": "\n".join(lines) + "\n"}
    ]
    for cam in CAMS:
        content.append(picture(cam, robot.images[cam])[1])
    return {
        "model": MODEL,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0,
        "max_tokens": 2048,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
        "chat_template_kwargs": {"enable_thinking": True},
    }


def replay(
    options: argparse.Namespace,
    frame: str,
    events: Sequence[Mapping[str, Any]],
    log: Callable[[dict[str, Any]], None],
    *,
    chat_url: str,
    profile: RobotProfile | None = None,
) -> None:
    robot = sample(options.run / frame, profile=profile)
    task = events[0]["task"]
    history = prior(events, frame)
    log(
        {
            "frame": frame,
            "mode": options.mode,
            "task": task,
            "history": len(history) if options.mode == "x1" else 0,
            "state": brief_state(robot),
        }
    )
    crop: Image.Image | None = None
    for turn in range(1, options.turns + 1):
        if options.mode == "official":
            body = official(robot, task, options.upstream)
        else:
            body = prompt(robot, task, history, crop, model=MODEL)
        stats: dict[str, Any] = {}

        def emit(event: dict[str, Any]) -> None:
            if "inference" in event:
                stats.update(
                    {
                        k: v
                        for k, v in event["inference"].items()
                        if k not in ("reasoning", "content")
                    }
                )

        calls = stream_calls(chat_url, body, emit)
        log({"frame": frame, "turn": turn, "stats": stats, "calls": calls})
        if not calls:
            return
        call = calls[0]
        fn = call["function"]
        name, args = fn["name"], json.loads(fn["arguments"])
        if options.mode == "official":
            if name == "python":
                tree = ast.parse(args["code"])
                log(
                    {
                        "frame": frame,
                        "syntax": "ok",
                        "methods": [
                            n.func.attr
                            for n in ast.walk(tree)
                            if isinstance(n, ast.Call)
                            and isinstance(n.func, ast.Attribute)
                        ],
                    }
                )
            return
        if name == "finish":
            return
        result, crop = invoke(robot, name, args, live=False)
        if name in MOTIONS:
            log(
                {
                    "frame": frame,
                    "preview": name,
                    "executed": result["executed"],
                    "request": result["request"],
                }
            )
            return
        outcome = feedback(name, result)
        log({"frame": frame, "observation": outcome})
        remember(history, call, outcome)
    log({"frame": frame, "status": "observation budget exhausted"})


def main() -> None:
    services = load_services_config()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--run",
        type=Path,
        default=resolve_default_replay_run(),
        help="Archived episode folder containing events.jsonl and frame subdirectories",
    )
    cli.add_argument(
        "--robot",
        default=os.environ.get(ENV_ROBOT, "x1_311_v3"),
        help="Robot profile ID or JSON path",
    )
    cli.add_argument(
        "--upstream",
        type=Path,
        default=services.nativerua_source,
        help="NativeRUA upstream checkout path",
    )
    cli.add_argument("--mode", choices=["official", "x1"], default="x1")
    cli.add_argument("--turns", type=int, default=6)
    cli.add_argument(
        "frames", nargs="*", default=["7925611", "7999786", "8044233"]
    )
    opts = cli.parse_args()
    if opts.run is None:
        cli.error("--run <episode_dir> (or X1_NATIVERUA_REPLAY_RUN) is required")
    profile = load_profile(opts.robot)
    events = [
        json.loads(s)
        for s in (opts.run / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for frame in opts.frames:
        replay(
            opts,
            frame,
            events,
            lambda row: print(json.dumps(row, ensure_ascii=False), flush=True),
            chat_url=services.nativerua_vllm_chat_url,
            profile=profile,
        )


if __name__ == "__main__":
    main()
