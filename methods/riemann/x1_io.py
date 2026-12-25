"""X1 sensor binding and prompt variant for the unmodified Riemann-RUA runtime.

Derives ``camera_calibration`` label and ``table_z_m`` dynamically from
``RobotProfile`` / ``observation.json`` (fixing the legacy hardcoded machine ID)
and preserves the 0.145 m (``-GRASP_REACH``) virtual flange compensation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from PIL import Image
import yaml

try:
    import riemann_rua  # noqa: F401
except ImportError:
    from x1_core.services import activate_third_party_source

    activate_third_party_source("riemann", "policy/Riemann-RUA/runtime/src")

from riemann_rua.adapters.robodojo.clean.driver import CLEAN_ROBODOJO
from riemann_rua.adapters.robodojo.clean.host import MOTIONS, RobotHost, point_of
from riemann_rua.adapters.robodojo.clean.scene import Scene, View
from riemann_rua.adapters.robodojo.clean.state import ArmReading, Snapshot
from riemann_rua.adapters.robodojo.xpl.bridge import Bridge
from riemann_rua.adapters.robodojo.xpl.session import RoboDojoSession
from riemann_rua.core.runtime.kernel import Stop
from riemann_rua.harness.config import HarnessSettings
from riemann_rua.harness.episode import HarnessEpisode
from riemann_rua.harness.prompts import PROMPTS
from riemann_rua.robot.control.chain import slide
from riemann_rua.robot.control.rig import GRASP_REACH
from riemann_rua.robot.perception import spots
from riemann_rua.robot.perception.cameras import Camera, check_cam
from riemann_rua.robot.perception.rgb import hull
from riemann_rua.robot.results import Spot

try:
    from x1_core.kinematics.cameras import unpad_letterbox_pixels_to_grid
    from x1_core.profile import ENV_ROBOT, RobotProfile, load_profile
except ImportError:  # Standalone remote execution fallback on H20
    RobotProfile = Any  # type: ignore[assignment,misc]
    ENV_ROBOT = "X1_ROBOT"
    load_profile = None  # type: ignore[assignment]

    def unpad_letterbox_pixels_to_grid(
        pixels: Any,
        rect: Sequence[int | float],
        grid_shape_hw: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        uv = np.asarray(pixels, dtype=float).reshape(-1, 2)
        r = np.asarray(rect, dtype=float)
        grid_wh = np.array([grid_shape_hw[1], grid_shape_hw[0]], dtype=float)
        ij = np.rint((uv - r[:2] + 0.5) * (grid_wh / r[2:]) - 0.5).astype(int)
        valid = ((ij >= 0) & (ij < grid_wh.astype(int))).all(axis=1)
        return ij, valid


DEFAULT_TABLE_Z_M = 0.750
VARIANTS = Path(__file__).resolve().parent / "prompt-draft" / "prompts" / "robodojo"


def format_camera_calibration_label(machine_id: str, *, rgbd: bool) -> str:
    """Build the dynamic ``camera_calibration`` task-card tag from ``profile.machine_id``."""
    mid = machine_id.strip()
    if not mid:
        raise ValueError("machine_id must be a non-empty string")
    return f"X1 {mid} RGB-D" if rgbd else f"X1 {mid} RGB"


def compensate_upstream_flange_advance(
    tcp_matrix: Any,
    reach_m: float = GRASP_REACH,
) -> np.ndarray:
    """Shift observed nominal TCP back by ``reach_m`` (0.145 m) along local +X so
    upstream ``task_card`` / ``RobotHost`` advancing by ``GRASP_REACH`` recovers the exact TCP.
    """
    return slide(np.array(tcp_matrix, dtype=float), -float(reach_m))


class HeadDepth:
    """Registered optical-axis depth back-projector on full 640x480 letterboxed frames."""

    def __init__(
        self,
        camera: Camera,
        mm: np.ndarray,
        rect: Sequence[int | float],
    ) -> None:
        self.camera = camera
        self.mm = mm
        self.rect = tuple(float(v) for v in rect)

    def points(self, pixels: Any) -> np.ndarray:
        uv = np.asarray(pixels, dtype=float).reshape(-1, 2)
        ij, valid = unpad_letterbox_pixels_to_grid(uv, self.rect, self.mm.shape)
        x, y = ij[valid].T
        z = self.mm[y, x].astype(float) * 0.001
        good = np.isfinite(z) & (z > 0.0)
        if not np.any(good):
            return np.empty((0, 3), dtype=float)
        rays = self.camera.rays(uv[valid][good])
        return (
            self.camera.position
            + rays * (z[good] / (rays @ self.camera.axis))[:, None]
        )

    def spot(self, pixel: Sequence[float]) -> Spot:
        hits = self.points([pixel])
        xyz = tuple(hits[0].tolist()) if len(hits) else None
        return Spot(
            xyz,
            "head",
            pixel,
            "registered X1 head RGB-D",
            warning=None
            if xyz
            else "No depth at this pixel (padding or missing sample)",
        )


class X1Views(Scene):
    def _pictures(self, snap: Snapshot) -> dict[str, View]:
        return {
            k: View(k, snap.seq, camera, snap.images[k], {})
            for k, camera in self.host.cameras_now().items()
        }

    def _measure(self, target: Any, allowed: Any, **kwargs: Any) -> Any:
        if (
            self.host.depth is not None
            and target.view.cam == "head"
            and target.given is None
        ):
            allowed = ["head"]
        return super()._measure(target, allowed, **kwargs)

    def _solve(
        self, sights: Any, height: Any, floor: float, notes: list[str]
    ) -> Any:
        if (
            self.host.depth is not None
            and len(sights) == 1
            and sights[0].cam == "head"
        ):
            sight = sights[0]
            xyz = self.host.depth.points(np.argwhere(sight.mask)[:, ::-1])
            if len(xyz):
                top = float(np.percentile(xyz[:, 2], 90))
                if top > floor:
                    shape = hull.single(sight, floor, height=top - floor)
                    if shape.ok:
                        notes.append(
                            f"X1 head RGB-D: visible top p90, support assumed at z={floor:.3f}"
                        )
                        return shape, sights
            notes.append("RGB estimate: no usable head depth fit for this outline")
        return super()._solve(sights, height, floor, notes)


class X1Host(RobotHost):
    depth: HeadDepth | None = None

    def cameras_now(self, cams: Any = None) -> dict[str, Camera]:
        return self.sensors

    def _to_world(
        self,
        cam: str,
        xy: Any,
        *,
        z: float | None = None,
        pair: Any = None,
    ) -> Any:
        cam = check_cam(cam)
        if np.ndim(xy) == 2:
            return [self._to_world(cam, row, z=z, pair=pair) for row in xy]
        camera = self.sensors[cam]
        pixel = spots.pixel_of(xy, camera)
        if z is not None and pair is not None:
            raise TypeError("give z= or pair=, not both")
        if z is not None:
            return spots.on_plane(
                camera, pixel, float(z), f"plane z = {z}", table_z=self.rig.table_z
            )
        if pair is not None:
            return spots.from_pair(self.sensors, cam, pixel, pair)
        if cam == "head" and self.depth is not None:
            return self.depth.spot(pixel)
        return self.scene.surface_spot(cam, pixel)


class X1Observation(RoboDojoSession):
    """Offline or single-frame X1 observation session for upstream ``HarnessEpisode``."""

    host_type = X1Host

    def __init__(
        self,
        folder: str | Path,
        *,
        profile: RobotProfile | None = None,
    ) -> None:
        super().__init__(Bridge(), {})
        self.folder = Path(folder).resolve()
        self.profile = profile
        self.machine_id: str | None = (
            profile.machine_id if profile is not None else None
        )
        self.table_z_m: float = (
            float(profile.table.table_z_m)
            if (profile is not None and profile.table.table_z_m is not None)
            else DEFAULT_TABLE_Z_M
        )

    def _resolve_machine_id(self, obs_data: Mapping[str, Any] | None = None) -> str:
        if self.profile is not None:
            return self.profile.machine_id
        if obs_data is not None and isinstance(obs_data.get("machine_id"), str) and obs_data["machine_id"].strip():
            return str(obs_data["machine_id"]).strip()
        if self.machine_id:
            return self.machine_id
        if load_profile is not None:
            loaded = load_profile(os.environ.get(ENV_ROBOT, "x1_311_v3"))
            return loaded.machine_id
        raise ValueError("Cannot resolve machine_id: provide RobotProfile or machine_id in observation.json")

    def prompt_folder(self) -> str:
        return str(self.folder / "prompts")

    def prompt_variant(self) -> str:
        return "x1"

    def timing_note(self) -> str:
        return (
            "X1 preview uses a fixed observation. The first motion request ends "
            "the preview without execution."
        )

    def open(self, settings: Any, rec: Any, attach: Any) -> None:
        self.rec = rec
        self.attach = attach
        dest = Path(self.prompt_folder())
        dest.mkdir(exist_ok=True)
        for base in (PROMPTS / self.bench).glob("*.md"):
            if "." not in base.stem:
                shutil.copyfile(base, dest / base.name)
                variant = VARIANTS / f"{base.stem}.{self.prompt_variant()}.md"
                shutil.copyfile(variant, dest / variant.name)
        data = json.loads(
            (self.folder / "observation.json").read_text(encoding="utf-8")
        )
        pictures = {
            k: np.asarray(Image.open(self.folder / f"{k}.png").convert("RGB"))
            for k in data["cameras"]
        }
        mm = (
            np.load(self.folder / "head_mm.npy", allow_pickle=False)
            if "head_depth" in data
            else None
        )
        self.install(data, pictures, mm, 0, 0)
        self.perception = True

    def install(
        self,
        data: Mapping[str, Any],
        pictures: dict[str, np.ndarray],
        mm: np.ndarray | None,
        seq: int,
        step: int,
    ) -> None:
        self.machine_id = self._resolve_machine_id(data)
        if self.profile is not None and self.profile.table.table_z_m is not None:
            self.table_z_m = float(self.profile.table.table_z_m)
        elif data.get("table_z_m") is not None:
            self.table_z_m = float(data["table_z_m"])

        rig = CLEAN_ROBODOJO.on_table(self.table_z_m)
        # task_card and RobotHost both advance link6 by GRASP_REACH (0.145 m).
        # Express observed nominal TCP as a virtual flange so 145 mm is not counted twice.
        arms = {
            k: ArmReading(
                np.asarray(v["joints"]),
                compensate_upstream_flange_advance(v["tcp"]),
                v["opening"],
            )
            for k, v in data["arms"].items()
        }
        snap = Snapshot(seq, arms, pictures, data["instruction"], step=step)
        if self.host is None:
            self.first = snap
            self.host = self.host_type(
                self.bridge,
                snap,
                scene=X1Views(log=self.rec.event),
                log=self.rec.event,
                attach=self.attach,
                rig=rig,
            )
        else:
            self.host.snap = self.host.driver.now = snap
        self.host.grasped = {k: v["holding"] for k, v in data["arms"].items()}
        self.host.sensors = {
            k: Camera.from_cv(k, v["K"], v["T"], 640, 480)
            for k, v in data["cameras"].items()
        }
        self.host.depth = (
            HeadDepth(
                self.host.sensors["head"], mm, data["head_depth"]["rect"]
            )
            if mm is not None
            else None
        )
        self.rec.state(data["arms"])

    def card(self, settings: Any) -> tuple[str, dict[str, Any]]:
        text, used = super().card(settings)
        rgbd = self.host.depth is not None
        mid = self._resolve_machine_id()
        used["camera_calibration"] = format_camera_calibration_label(
            mid, rgbd=rgbd
        )
        if rgbd:
            text += (
                "\nRegistered head depth is available. robot.to_world('head', (u, v)) "
                "reads the visible surface directly. Use z= only for a known plane. "
                "Head-mask measurements estimate top height from depth. Wrist views are RGB.\n"
            )
        else:
            text += "\nRGB-only snapshot. No registered depth is available.\n"
        used["prompt_variant"] = self.prompt_variant()
        used["table_z_m"] = self.host.rig.table_z
        return text, used

    def dispatch(self, name: str, args: Any, kwargs: Any) -> Any:
        if name in MOTIONS:
            if name == "goto" and len(args) > 1 and args[1] is not None:
                args = (args[0], point_of(args[1]))
            payload = json.dumps(
                {"tool": name, "args": args, "kwargs": kwargs},
                default=lambda a: a.tolist() if hasattr(a, "tolist") else str(a),
            )
            (self.folder / "intent.json").write_text(payload, encoding="utf-8")
            self.bridge.conclude({})
            raise Stop("End of X1 snapshot; no command was sent.")
        return super().dispatch(name, args, kwargs)

    def conclude(self, timeout_s: float) -> Any:
        self.bridge.conclude({})
        return self.bridge.verdict


if __name__ == "__main__":
    target_folder = Path(sys.argv[1]).resolve()
    config = yaml.safe_load(
        Path("policy/Riemann-RUA/deploy.yml").read_text(encoding="utf-8")
    )
    episode = HarnessEpisode(
        X1Observation(target_folder),
        HarnessSettings.from_config(config),
        target_folder / "results",
        model_config=config,
    )
    episode.run()
    print(
        episode.rec.dir,
        episode.end,
        episode.turns,
        episode.robot_calls,
        flush=True,
    )
    if episode.errors:
        raise RuntimeError(episode.errors)
