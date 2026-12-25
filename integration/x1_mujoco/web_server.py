"""Read-only localhost viewer for MuJoCo runs. Serving never instantiates a controller."""

import argparse
import json
import io
import re
from PIL import Image
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from functools import lru_cache
from layout import load_model, read_layout
from scene import HERE, ROOT, XML, build

RUNS = HERE / "runs"
WEB = HERE / "web"
THREE = ROOT / "work/official/ksystem-host/node_modules/three"
STATIC = {
    "/": WEB / "index.html",
    "/style.css": WEB / "style.css",
    "/app.js": WEB / "app.js",
    "/three.module.min.js": THREE / "build/three.module.min.js",
    "/three.core.min.js": THREE / "build/three.core.min.js",
    "/orbit.js": THREE / "examples/jsm/controls/OrbitControls.js",
}
MIME = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".css": "text/css",
    ".png": "image/png",
}
model = mj.MjModel.from_xml_path(str(XML if XML.exists() else build()))
geoms = [
    dict(
        name=model.geom(i).name,
        mesh=int(model.geom_dataid[i]),
        size=model.geom_size[i].tolist(),
        rgb=model.geom_rgba[i, :3].tolist(),
    )
    for i in range(1, model.ngeom)
]
mesh_bytes = model.mesh_vert.tobytes() + model.mesh_face.astype("<u4").tobytes()
scene = dict(
    geoms=geoms,
    faces=model.mesh_faceadr.tolist(),
    verts=model.mesh_vertadr.tolist(),
    nverts=model.nmeshvert,
    nfaces=model.nmeshface,
)


def runs():
    return {
        p.name: p
        for p in sorted(RUNS.glob("sim-*"), reverse=True)
        if not p.is_symlink()
        and ((p / "qpos.npy").exists() or (p / "stream.bin").exists())
    }


def info(p):
    final = p / "qpos.npy"
    f = final if final.exists() else p / "stream.bin"
    gallery = p / "model-images"
    version = max(
        f.stat().st_mtime_ns, gallery.stat().st_mtime_ns if gallery.exists() else 0
    )
    return dict(
        id=p.name,
        done=f == final,
        version=version // 1000000,
        raw=(p / "initial/raw/head.png").is_file(),
        turns=len(list(gallery.glob("*.json"))),
    )


def timeline(p):
    desc = info(p)
    commands = {}
    end_times = {}
    if (p / "events.jsonl").exists():
        with (p / "events.jsonl").open() as lines:
            for line in lines:
                if not line.endswith("\n"):
                    break
                event = json.loads(line)
                if "command" in event:
                    c = event["command"]
                    commands[c["id"]] = dict(c, start=event["sim_s"])
                if "action" in event:
                    a = event["action"]
                    end_times[a["id"]] = event["sim_s"]
                    if a["id"] in commands:
                        commands[a["id"]].update(
                            end=event["sim_s"], ok=a["ok"], held=a.get("holding")
                        )
                if "stacked" in event:
                    desc.update(stacked=event["stacked"], offset=event["offset_mm"])
    obs = json.loads((p / "initial/observation.json").read_text())
    steps = []
    for snap in [p / "initial", *sorted(p.glob("step-*"))]:
        if not (snap / "detail.png").exists():
            continue
        stamp = snap / "sim_s.txt"
        t = 0 if snap.name == "initial" else end_times.get(int(snap.name[5:]))
        if stamp.exists():
            t = float(stamp.read_text())
        if t is not None:
            steps.append(dict(name=snap.name, t=t))
    inputs = [
        dict(turn=int(f.stem), images=json.loads(f.read_text()))
        for f in sorted((p / "model-images").glob("*.json"))
    ]
    return dict(
        desc,
        steps=steps,
        task=obs["instruction"],
        actions=list(commands.values()),
        inputs=inputs,
    )


@lru_cache(maxsize=4)
def variant_model(layout_json):
    return load_model(XML, json.loads(layout_json))


def poses(p):
    layout = read_layout(p)
    scene_model = variant_model(json.dumps(layout, sort_keys=True)) if layout else model
    if (p / "qpos.npy").exists():
        q = np.load(p / "qpos.npy", allow_pickle=False)
    else:
        raw = (p / "stream.bin").read_bytes()
        size = model.nq * 4
        q = np.frombuffer(raw[: len(raw) // size * size], dtype="<f4").reshape(
            -1, model.nq
        )
    d = mj.MjData(scene_model)
    out = np.empty((len(q), len(geoms) * 7 + 8), dtype="<f4")
    for frame, values in zip(out, q):
        d.qpos[:] = values
        mj.mj_fwdPosition(scene_model, d)
        pose = frame[:-8].reshape(-1, 7)
        pose[:, :3] = d.geom_xpos[1:]
        pose[:, 3:] = Rotation.from_matrix(d.geom_xmat[1:].reshape(-1, 3, 3)).as_quat()
        for i, side in enumerate("lr"):
            x, y, z = d.body(side + "_ee_frame").xpos
            opening = np.clip(d.joint(side + "_claw_r_joint").qpos[0] / -1.45, 0, 1)
            frame[len(geoms) * 7 + i * 4 : len(geoms) * 7 + i * 4 + 4] = [
                -y * 1000,
                x * 1000,
                z * 1000,
                opening * 100,
            ]
    return out.tobytes()


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, kind="application/json"):
        if kind == "application/json":
            data = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header(
            "Cache-Control",
            "no-store" if kind != "application/octet-stream" else "no-cache",
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        try:
            if path in STATIC:
                f = STATIC[path]
                return self.reply(f.read_bytes(), MIME[f.suffix])
            if path == "/scene":
                return self.reply(scene)
            if path == "/meshes":
                return self.reply(mesh_bytes, "application/octet-stream")
            if path == "/runs":
                return self.reply([info(p) for p in runs().values()])
            match path.split("/"):
                case ["", "run", key, resource]:
                    p = runs()[key]
                    if resource == "timeline":
                        return self.reply(timeline(p))
                    if resource == "poses":
                        return self.reply(poses(p), "application/octet-stream")
                case ["", "run", key, "input", name] if re.fullmatch(
                    r"[a-f0-9]{64}\.(jpg|png)", name
                ):
                    img = runs()[key] / "model-images" / name
                    return self.reply(
                        img.read_bytes(),
                        "image/jpeg" if name.endswith(".jpg") else "image/png",
                    )
                case ["", "run", key, step, "raw", cam] if cam in (
                    "head",
                    "left_wrist",
                    "right_wrist",
                ):
                    if step == "initial" or re.fullmatch(r"step-[0-9]+", step):
                        snap = runs()[key] / step
                        raw = snap / "raw" / (cam + ".png")
                        if raw.is_file():
                            return self.reply(raw.read_bytes(), "image/png")
                        # Legacy runs retained only letterboxed views. Recover content without resampling.
                        x, y, w, h = json.loads(
                            (snap / "observation.json").read_text()
                        )["head_depth"]["rect"]
                        with Image.open(snap / (cam + ".png")) as image:
                            buf = io.BytesIO()
                            image.crop((x, y, x + w, y + h)).save(buf, "PNG")
                            return self.reply(buf.getvalue(), "image/png")
                case ["", "run", key, step, cam] if cam in (
                    "head",
                    "left_wrist",
                    "right_wrist",
                    "detail",
                    "overview",
                ):
                    if step == "initial" or (
                        step.startswith("step-") and step[5:].isdigit()
                    ):
                        return self.reply(
                            (runs()[key] / step / (cam + ".png")).read_bytes(),
                            "image/png",
                        )
            self.send_error(404)
        except (KeyError, FileNotFoundError):
            self.send_error(404)
        except (ConnectionResetError, BrokenPipeError):
            pass

    do_HEAD = do_GET

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8789)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()
