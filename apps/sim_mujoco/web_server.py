"""Read-only localhost viewer for MuJoCo runs. Never connects to physical controllers."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from apps.sim_mujoco.layout import load_model, read_layout
from apps.sim_mujoco.paths import SimPaths, resolve_sim_paths, resolve_sim_profile
from apps.sim_mujoco.scene import build
from x1_core.profile import ENV_ROBOT
from x1_core.services import load_services_config
import os


MIME: dict[str, str] = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".css": "text/css",
    ".png": "image/png",
}


def static_routes(paths: SimPaths) -> dict[str, Path]:
    return {
        "/": paths.web_dir / "index.html",
        "/style.css": paths.web_dir / "style.css",
        "/app.js": paths.web_dir / "app.js",
        "/three.module.min.js": paths.three_dir / "build" / "three.module.min.js",
        "/three.core.min.js": paths.three_dir / "build" / "three.core.min.js",
        "/orbit.js": paths.three_dir / "examples" / "jsm" / "controls" / "OrbitControls.js",
    }


def list_runs(runs_dir: Path) -> dict[str, Path]:
    if not runs_dir.exists():
        return {}
    return {
        p.name: p
        for p in sorted(runs_dir.glob("sim-*"), reverse=True)
        if not p.is_symlink()
        and ((p / "qpos.npy").exists() or (p / "stream.bin").exists())
    }


def run_info(run_dir: Path) -> dict[str, Any]:
    final = run_dir / "qpos.npy"
    active = final if final.exists() else run_dir / "stream.bin"
    gallery = run_dir / "model-images"
    version = max(
        active.stat().st_mtime_ns,
        gallery.stat().st_mtime_ns if gallery.exists() else 0,
    )
    return {
        "id": run_dir.name,
        "done": active == final,
        "version": version // 1_000_000,
        "raw": (run_dir / "initial" / "raw" / "head.png").is_file(),
        "turns": len(list(gallery.glob("*.json"))) if gallery.exists() else 0,
    }


def run_timeline(run_dir: Path) -> dict[str, Any]:
    desc = run_info(run_dir)
    commands: dict[Any, dict[str, Any]] = {}
    end_times: dict[Any, float] = {}
    events_path = run_dir / "events.jsonl"
    if events_path.exists():
        with events_path.open(encoding="utf-8") as lines:
            for line in lines:
                if not line.endswith("\n"):
                    break
                event = json.loads(line)
                if "command" in event:
                    cmd = event["command"]
                    commands[cmd["id"]] = dict(cmd, start=event["sim_s"])
                if "action" in event:
                    act = event["action"]
                    end_times[act["id"]] = event["sim_s"]
                    if act["id"] in commands:
                        commands[act["id"]].update(
                            end=event["sim_s"],
                            ok=act["ok"],
                            held=act.get("holding"),
                        )
                if "stacked" in event:
                    desc.update(stacked=event["stacked"], offset=event["offset_mm"])
    obs = json.loads(
        (run_dir / "initial" / "observation.json").read_text(encoding="utf-8")
    )
    steps: list[dict[str, Any]] = []
    for snap in [run_dir / "initial", *sorted(run_dir.glob("step-*"))]:
        if not (snap / "detail.png").exists():
            continue
        stamp = snap / "sim_s.txt"
        t: float | None = (
            0.0 if snap.name == "initial" else end_times.get(int(snap.name[5:]))
        )
        if stamp.exists():
            t = float(stamp.read_text(encoding="utf-8"))
        if t is not None:
            steps.append({"name": snap.name, "t": t})
    gallery = run_dir / "model-images"
    inputs = (
        [
            {"turn": int(f.stem), "images": json.loads(f.read_text(encoding="utf-8"))}
            for f in sorted(gallery.glob("*.json"))
        ]
        if gallery.exists()
        else []
    )
    return dict(
        desc,
        steps=steps,
        task=obs["instruction"],
        actions=list(commands.values()),
        inputs=inputs,
    )


@dataclass
class _CompiledScene:
    model: Any
    geoms: list[dict[str, Any]]
    mesh_bytes: bytes
    scene_meta: dict[str, Any]


class MuJoCoSceneProvider:
    """Lazy MuJoCo model & forward-kinematics pose evaluator."""

    def __init__(self, paths: SimPaths) -> None:
        self.paths = paths
        self._compiled: _CompiledScene | None = None

    def _ensure_loaded(self) -> _CompiledScene:
        if self._compiled is not None:
            return self._compiled
        import mujoco as mj

        xml_path = (
            self.paths.xml_path if self.paths.xml_path.exists() else build()
        )
        model = mj.MjModel.from_xml_path(str(xml_path))
        geoms = [
            {
                "name": model.geom(i).name,
                "mesh": int(model.geom_dataid[i]),
                "size": model.geom_size[i].tolist(),
                "rgb": model.geom_rgba[i, :3].tolist(),
            }
            for i in range(1, model.ngeom)
        ]
        mesh_bytes = (
            model.mesh_vert.tobytes() + model.mesh_face.astype("<u4").tobytes()
        )
        scene_meta = {
            "geoms": geoms,
            "faces": model.mesh_faceadr.tolist(),
            "verts": model.mesh_vertadr.tolist(),
            "nverts": int(model.nmeshvert),
            "nfaces": int(model.nmeshface),
        }
        self._compiled = _CompiledScene(
            model=model,
            geoms=geoms,
            mesh_bytes=mesh_bytes,
            scene_meta=scene_meta,
        )
        return self._compiled

    @lru_cache(maxsize=4)
    def _variant_model(self, layout_json: str) -> Any:
        return load_model(self.paths.xml_path, json.loads(layout_json))

    def scene_json(self) -> dict[str, Any]:
        return self._ensure_loaded().scene_meta

    def meshes_blob(self) -> bytes:
        return self._ensure_loaded().mesh_bytes

    def poses_blob(self, run_dir: Path) -> bytes:
        import mujoco as mj

        compiled = self._ensure_loaded()
        layout = read_layout(run_dir)
        scene_model = (
            self._variant_model(json.dumps(layout, sort_keys=True))
            if layout
            else compiled.model
        )
        qpos_file = run_dir / "qpos.npy"
        if qpos_file.exists():
            q = np.load(qpos_file, allow_pickle=False)
        else:
            raw = (run_dir / "stream.bin").read_bytes()
            size = compiled.model.nq * 4
            q = np.frombuffer(
                raw[: len(raw) // size * size], dtype="<f4"
            ).reshape(-1, compiled.model.nq)
        data = mj.MjData(scene_model)
        ngeoms = len(compiled.geoms)
        out = np.empty((len(q), ngeoms * 7 + 8), dtype="<f4")
        for frame, values in zip(out, q):
            data.qpos[:] = values
            mj.mj_fwdPosition(scene_model, data)
            pose = frame[:-8].reshape(-1, 7)
            pose[:, :3] = data.geom_xpos[1:]
            pose[:, 3:] = Rotation.from_matrix(
                data.geom_xmat[1:].reshape(-1, 3, 3)
            ).as_quat()
            for idx, side in enumerate("lr"):
                x, y, z = data.body(f"{side}_ee_frame").xpos
                opening = np.clip(
                    data.joint(f"{side}_claw_r_joint").qpos[0] / -1.45, 0.0, 1.0
                )
                frame[ngeoms * 7 + idx * 4 : ngeoms * 7 + idx * 4 + 4] = [
                    -y * 1000.0,
                    x * 1000.0,
                    z * 1000.0,
                    opening * 100.0,
                ]
        return out.tobytes()


class SimViewerHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        paths: SimPaths,
        scene_provider: Any | None = None,
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.paths = paths
        self.static_map = static_routes(paths)
        self.scene_provider = (
            scene_provider
            if scene_provider is not None
            else MuJoCoSceneProvider(paths)
        )


class SimViewerHandler(BaseHTTPRequestHandler):
    server: SimViewerHTTPServer

    def reply(self, data: Any, kind: str = "application/json") -> None:
        raw = json.dumps(data).encode("utf-8") if kind == "application/json" else data
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header(
            "Cache-Control",
            "no-store" if kind != "application/octet-stream" else "no-cache",
        )
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(raw)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        runs_map = list_runs(self.server.paths.runs_dir)
        try:
            if path in self.server.static_map:
                f = self.server.static_map[path]
                self.reply(f.read_bytes(), MIME[f.suffix])
                return
            if path == "/scene":
                self.reply(self.server.scene_provider.scene_json())
                return
            if path == "/meshes":
                self.reply(
                    self.server.scene_provider.meshes_blob(),
                    "application/octet-stream",
                )
                return
            if path == "/runs":
                self.reply([run_info(p) for p in runs_map.values()])
                return
            parts = path.split("/")
            if len(parts) == 4 and parts[0] == "" and parts[1] == "run":
                _, _, key, resource = parts
                run_dir = runs_map[key]
                if resource == "timeline":
                    self.reply(run_timeline(run_dir))
                    return
                if resource == "poses":
                    self.reply(
                        self.server.scene_provider.poses_blob(run_dir),
                        "application/octet-stream",
                    )
                    return
            elif (
                len(parts) == 5
                and parts[0] == ""
                and parts[1] == "run"
                and parts[3] == "input"
                and re.fullmatch(r"[a-f0-9]{64}\.(jpg|png)", parts[4])
            ):
                key, name = parts[2], parts[4]
                img = runs_map[key] / "model-images" / name
                self.reply(
                    img.read_bytes(),
                    "image/jpeg" if name.endswith(".jpg") else "image/png",
                )
                return
            elif (
                len(parts) == 6
                and parts[0] == ""
                and parts[1] == "run"
                and parts[4] == "raw"
                and parts[5] in ("head", "left_wrist", "right_wrist")
            ):
                key, step, cam = parts[2], parts[3], parts[5]
                if step == "initial" or re.fullmatch(r"step-[0-9]+", step):
                    snap = runs_map[key] / step
                    raw = snap / "raw" / f"{cam}.png"
                    if raw.is_file():
                        self.reply(raw.read_bytes(), "image/png")
                        return
                    x, y, w, h = json.loads(
                        (snap / "observation.json").read_text(encoding="utf-8")
                    )["head_depth"]["rect"]
                    with Image.open(snap / f"{cam}.png") as image:
                        buf = io.BytesIO()
                        image.crop((x, y, x + w, y + h)).save(buf, "PNG")
                        self.reply(buf.getvalue(), "image/png")
                        return
            elif (
                len(parts) == 5
                and parts[0] == ""
                and parts[1] == "run"
                and parts[4]
                in ("head", "left_wrist", "right_wrist", "detail", "overview")
            ):
                key, step, cam = parts[2], parts[3], parts[4]
                if step == "initial" or (
                    step.startswith("step-") and step[5:].isdigit()
                ):
                    self.reply(
                        (runs_map[key] / step / f"{cam}.png").read_bytes(),
                        "image/png",
                    )
                    return
            self.send_error(404)
        except (KeyError, FileNotFoundError):
            self.send_error(404)
        except (ConnectionResetError, BrokenPipeError):
            pass

    do_HEAD = do_GET

    def log_message(self, *args: Any) -> None:
        pass


def make_viewer_server(
    *,
    port: int | None = None,
    host: str | None = None,
    paths: SimPaths | None = None,
    scene_provider: Any | None = None,
) -> SimViewerHTTPServer:
    services = load_services_config()
    resolved_paths = (
        paths
        if paths is not None
        else resolve_sim_paths(
            profile=resolve_sim_profile(),
            services=services,
        )
    )
    bind_host = host if host is not None else services.local_host
    bind_port = services.sim_viewer_port if port is None else int(port)
    return SimViewerHTTPServer(
        (bind_host, bind_port),
        SimViewerHandler,
        paths=resolved_paths,
        scene_provider=scene_provider,
    )


def main() -> None:
    services = load_services_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot",
        default=os.environ.get(ENV_ROBOT, "x1_311_v3"),
        help="Robot profile ID or JSON path",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=services.sim_viewer_port,
        help="Loopback HTTP port (default from configs/services.json)",
    )
    args = parser.parse_args()
    paths = resolve_sim_paths(
        profile=resolve_sim_profile(args.robot), services=services
    )
    with make_viewer_server(port=args.port, paths=paths) as server:
        print(f"http://{services.local_host}:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
