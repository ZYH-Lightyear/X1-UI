"""Read-only player. Serve only files listed in the published catalog."""
import json
from pathlib import Path

from aiohttp import web

ROOT = Path(__file__).resolve().parent / "site"
INDEX = ROOT / "catalog.js"

def files():
    data = json.loads(INDEX.read_text().removeprefix("window.archive = "))
    names = {"index.html", "app.js", "style.css", "catalog.js"}
    names.update(p["art"] for p in data["policies"])
    for run in data["runs"]:
        names.add(run["poster"])
        names.update(view["src"] for view in run["views"])
    return {name: ROOT / name for name in names}

async def serve(request):
    name = request.match_info["name"] or "index.html"
    path = files().get(name)
    if not path or not path.is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(path, headers={
        "Cache-Control": "public, max-age=86400" if path.suffix == ".mp4" else "no-cache",
        "X-Robots-Tag": "noindex, nofollow",
        "Referrer-Policy": "no-referrer",
    })

app = web.Application()
app.router.add_get("/{name:.*}", serve)
web.run_app(app, host="127.0.0.1", port=18797, access_log=None)
