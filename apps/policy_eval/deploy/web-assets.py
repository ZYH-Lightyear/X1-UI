"""Build small image and text assets separately from the full-size recordings."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
base = Path(__file__).resolve().parent.parent
source = base / "portable"
out = base / "web-assets"
out.mkdir(exist_ok=True)
catalog = json.loads((source / "catalog.js").read_text(encoding="utf-8").removeprefix("window.archive = "))


def webp(src: str, width: int) -> str:
    target = Path(src).with_suffix(".webp")
    (out / target).parent.mkdir(exist_ok=True, parents=True)
    with Image.open(source / src) as image:
        image.thumbnail((width, width), Image.Resampling.LANCZOS)
        image.save(out / target, quality=78, method=5)
    return str(target)


for p in catalog["policies"]:
    p["art"] = webp(p["art"], 540)
for r in catalog["runs"]:
    r["poster"] = webp(r["poster"], 540)
for name in ("catalog.js", "app.js", "style.css", "index.html"):
    raw = (source / name).read_bytes()
    if name == "catalog.js":
        raw = (
            "window.archive = "
            + json.dumps(catalog, ensure_ascii=False, separators=(",", ":"))
        ).encode("utf-8")
    (out / name).write_bytes(raw)
    (out / (name + ".gz")).write_bytes(gzip.compress(raw, mtime=0))
