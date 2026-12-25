"""Generate a standalone, read-only GitHub Pages tree from the exported runs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
base = Path(__file__).resolve().parent.parent
web = base / "web-assets"
out = base / "pages"
catalog = json.loads((web / "catalog.js").read_text(encoding="utf-8").split(" = ", 1)[1])
assets = ["index.html", "app.js", "style.css", "catalog.js"]
assets += [p["art"] for p in catalog["policies"]]
assets += [r["poster"] for r in catalog["runs"]]
videos = [v["src"] for r in catalog["runs"] for v in r["views"]]
for name in assets:
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(web / name, out / name)
(out / ".nojekyll").touch()
(out / "videos").mkdir(exist_ok=True)


def encode(name: str) -> None:
    source, dest = base / "portable" / name, out / name
    if dest.exists() and dest.stat().st_mtime >= source.stat().st_mtime:
        return
    temp = dest.with_suffix(".partial.mp4")
    duration = float(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(source),
            ]
        )
    )
    rate = min(1600, int(92 * 1024 * 1024 * 8 / 1000 / duration))
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-threads",
            "3",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-map_metadata",
            "-1",
            "-vf",
            "scale='min(1600,iw)':-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "24",
            "-maxrate",
            str(rate) + "k",
            "-bufsize",
            str(2 * rate) + "k",
            "-movflags",
            "+faststart",
            str(temp),
        ],
        check=True,
    )
    temp.replace(dest)
    print(name, round(dest.stat().st_size / 1e6, 2), "MB", flush=True)


with ThreadPoolExecutor(max_workers=2) as workers:
    list(workers.map(encode, videos))
sizes = [(out / f).stat().st_size for f in assets + videos]
print(len(videos), "videos, total bytes", sum(sizes), "max", max(sizes))
if max(sizes) >= 100 * 1024**2 or sum(sizes) >= 10**9:
    sys.exit("Site exceeds Pages limits")
