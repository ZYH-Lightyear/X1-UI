"""Draw a single 1920x1080 Ora review dashboard frame. All motion numbers here are display-only."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from methods.ora.bridge import SIDES, EefPoseController


SIZE = (1920, 1080)
INK, MUTED, MINT, GOLD = "#edf3f7", "#9ab0c3", "#69dfc6", "#ffbe82"
PANEL = "#172637"


@lru_cache(None)
def font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = Path("/System/Library/Fonts") / ("Menlo.ttc" if mono else "STHeiti Medium.ttc")
    if path.is_file():
        return ImageFont.truetype(str(path), size)
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def wrap(text: str, width: int, size: int) -> list[str]:
    f = font(size)
    lines: list[str] = []
    for paragraph in text.splitlines():
        line = ""
        for word in re.findall(r"[!-~]+|.", paragraph):
            if line and f.getlength(line + word) > width:
                lines.append(line)
                line = ""
            if f.getlength(word) > width:
                for ch in word:
                    if f.getlength(line + ch) > width:
                        lines.append(line)
                        line = ""
                    line += ch
            else:
                line = (line + word).lstrip()
        lines.append(line)
    return lines


def action_table(actions: Sequence[Sequence[float]]) -> list[list[str]]:
    tables: list[list[str]] = [[], []]
    for i, row in enumerate(actions):
        for j in range(2):
            v = np.asarray(row[j * 10 : j * 10 + 10])
            rot = EefPoseController._rot6d_to_matrix(v[3:9], "display")
            xyz = v[:3] * 1000.0
            rv = Rotation.from_matrix(rot).as_rotvec(degrees=True)
            tables[j].append(
                f"{i + 1} " + "".join(f"{x:7.1f}" for x in [*xyz, *rv]) + f"{v[9] * 100:5.0f}%"
            )
    return tables


class Review:
    def __init__(self) -> None:
        self.prompt = ""
        self.text = ""
        self.receipt = ""
        self.text_kind = "Reasoning"
        self.turn: Any = None
        self.text_turn: Any = None
        self.rows: list[list[str]] | None = None

    def apply(self, e: Mapping[str, Any]) -> None:
        kind = e["type"]
        if kind == "start_episode":
            self.__init__()
            self.prompt = str(e.get("prompt", ""))
        elif kind == "user_chat":
            self.prompt = str(e.get("text", ""))
        elif kind == "chat_started" or (kind == "route" and e.get("route") != "action"):
            self.text_kind = "Chat" if kind == "chat_started" else "Reasoning"
            self.text_turn, self.text = e.get("turn_id"), ""
        elif kind == "text_delta":
            if self.text_turn != e.get("turn_id"):
                self.text_turn, self.text = e.get("turn_id"), ""
            self.text = (self.text + str(e.get("text", "")))[-1200:]
        elif kind == "action_chunk":
            self.turn = e.get("turn_id")
            self.receipt = "模型输出 · 等待执行回执"
            self.rows = None
            try:
                self.rows = action_table(e["actions"])
            except (ValueError, TypeError, IndexError, KeyError):
                self.receipt = "动作格式异常 · 见 events.jsonl"
        elif kind == "receipt":
            self.receipt = "  /  ".join(
                str(e[k]) for k in ("status", "reason", "detail", "error") if e.get(k)
            )
        elif kind == "error":
            self.receipt = str(e.get("message", "Error"))

    def draw(
        self,
        t: float,
        images: Sequence[Image.Image] | None,
        info: Mapping[str, Any] | None,
    ) -> Image.Image:
        im = Image.new("RGB", SIZE, "#0c1622")
        d = ImageDraw.Draw(im)

        def label(
            x: int,
            y: int,
            text: str,
            size: int = 22,
            color: str = INK,
            mono: bool = False,
        ) -> None:
            d.text((x, y), str(text), fill=color, font=font(size, mono), anchor="lt")

        label(28, 24, "ORA   /   X1", 30, MINT)
        label(245, 26, (wrap(self.prompt[:190], 1330, 25) or ["等待任务指令"])[0], 25)
        label(1640, 25, f"{int(t) // 60:02}:{t % 60:04.1f}   5 FPS", 24, MUTED, True)
        for j, (idx, name) in enumerate(((1, "左腕   LEFT"), (0, "头摄   HEAD"), (2, "右腕   RIGHT"))):
            x = 12 + 636 * j
            if images:
                im.paste(images[idx], (x, 80))
            else:
                d.rectangle((x, 80, x + 623, 430), PANEL)
                label(x + 218, 242, "暂无相机画面", 26, GOLD)
            d.rounded_rectangle((x + 12, 92, x + 174, 128), 8, "#101b27")
            label(x + 25, 101, name, 19)

        for x, y, right, bottom in [
            (12, 447, 1268, 775),
            (12, 790, 1268, 1062),
            (1284, 447, 1908, 1062),
        ]:
            d.rounded_rectangle((x, y, right, bottom), 16, PANEL)
        title = "ORA    /    动作块" + (f"    ·    Turn {self.turn}" if self.turn is not None else "")
        label(36, 470, title[:42], 24, MINT)
        label(610, 474, "相对位移 (mm)     旋转向量 (°)     夹爪闭合 (%)", 20, MUTED)
        for j, x in enumerate((36, 655)):
            label(
                x,
                519,
                ("L", "R")[j] + "      dX     dY     dZ     rX     rY     rZ   Grip",
                18,
                MUTED,
                True,
            )
            if self.rows:
                for i, row in enumerate(self.rows[j][:5]):
                    label(x, 553 + i * 33, row, 19, INK, True)
            else:
                label(x, 605, "等待模型输出", 21, MUTED)
        label(36, 735, (wrap(self.receipt[:140], 1190, 21) or ["尚无执行回执"])[0], 21, GOLD)
        label(36, 817, "X1    /    实测 TCP", 24, MINT)
        label(497, 820, "基座坐标系    XYZ (mm)    四元数 XYZW    夹爪原始读数", 20, MUTED)
        for i, side in enumerate(SIDES):
            y = 886 + 85 * i
            label(36, y, ("左臂", "右臂")[i], 23, MINT)
            if not info:
                label(145, y, "遥测不可用", 23, GOLD)
                continue
            a = info[side]
            p = a["ee_xquat_in_base"]
            label(127, y, " ".join(f"{v * 1000:7.1f}" for v in p[:3]), 22, INK, True)
            label(500, y, " ".join(f"{v:+.4f}" for v in p[3:]), 22, INK, True)
            label(1015, y, f"Grip {a['gripper_angle']:6.2f}", 22, INK, True)
        label(1310, 470, "ORA    /    " + self.text_kind, 24, MINT)
        lines = wrap(self.text, 564, 23)
        for i, line in enumerate(lines[-14:] or ["等待文本输出"]):
            label(1310, 533 + i * 36, line, 23, INK if lines else MUTED)
        return im
