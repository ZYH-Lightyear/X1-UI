"""X1 sensor binding and prompt variant for the unmodified Riemann-RUA runtime."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from riemann_rua.adapters.robodojo.clean.driver import CLEAN_ROBODOJO
from riemann_rua.adapters.robodojo.clean.host import MOTIONS, RobotHost, point_of
from riemann_rua.adapters.robodojo.clean.scene import Scene, View
from riemann_rua.adapters.robodojo.clean.state import Snapshot, ArmReading
from riemann_rua.adapters.robodojo.xpl.bridge import Bridge
from riemann_rua.adapters.robodojo.xpl.session import RoboDojoSession
from riemann_rua.core.runtime.kernel import Stop
from riemann_rua.harness.config import HarnessSettings
from riemann_rua.harness.episode import HarnessEpisode
from riemann_rua.harness.prompts import PROMPTS
from riemann_rua.robot.control.chain import slide
from riemann_rua.robot.control.rig import GRASP_REACH
from riemann_rua.robot.perception.cameras import Camera, check_cam
from riemann_rua.robot.perception import spots
from riemann_rua.robot.perception.rgb import hull
from riemann_rua.robot.results import Spot

X1_RIG = CLEAN_ROBODOJO.on_table(0.760)  # absolute world Z in metres, shared with base_link
VARIANTS = Path(__file__).resolve().parent / 'prompt-draft' / 'prompts' / 'robodojo'


class HeadDepth:
    """Registered optical-axis depth. Pixel coordinates refer to the full model frame."""
    def __init__(self, camera, mm, rect):
        self.camera = camera
        self.mm = mm
        self.offset = np.asarray(rect[:2])
        self.scale = np.asarray(mm.shape[::-1]) / rect[2:]

    def points(self, pixels):
        uv = np.asarray(pixels, dtype=float).reshape(-1, 2)
        ij = np.rint((uv - self.offset + .5) * self.scale - .5).astype(int)
        valid = ((ij >= 0) & (ij < self.mm.shape[::-1])).all(axis=1)
        x, y = ij[valid].T
        z = self.mm[y, x].astype(float) * .001
        good = np.isfinite(z) & (z > 0)
        # camera.rays returns unit rays. The X1 map stores Z, not Euclidean range.
        rays = self.camera.rays(uv[valid][good])
        return self.camera.position + rays * (z[good] / (rays @ self.camera.axis))[:, None]

    def spot(self, pixel):
        hits = self.points([pixel])
        xyz = tuple(hits[0].tolist()) if len(hits) else None
        return Spot(xyz, 'head', pixel, 'registered X1 head RGB-D',
                    warning=None if xyz else 'No depth at this pixel (padding or missing sample)')


class X1Views(Scene):
    def _pictures(self, snap):
        # No X5 mesh silhouettes over X1 pixels.
        return {k: View(k, snap.seq, camera, snap.images[k], {})
                for k, camera in self.host.cameras_now().items()}

    def _measure(self, target, allowed, **kwargs):
        # A head mask already has metric depth. Do not auto-match it to unrelated wrist pixels.
        if self.host.depth is not None and target.view.cam == 'head' and target.given is None:
            allowed = ['head']
        return super()._measure(target, allowed, **kwargs)

    def _solve(self, sights, height, floor, notes):
        if self.host.depth is not None and len(sights) == 1 and sights[0].cam == 'head':
            sight = sights[0]
            xyz = self.host.depth.points(np.argwhere(sight.mask)[:, ::-1])
            # Robust visible top, avoiding isolated depth spikes and lower side faces.
            if len(xyz):
                top = float(np.percentile(xyz[:, 2], 90))
                if top > floor:
                    shape = hull.single(sight, floor, height=top-floor)
                    if shape.ok:
                        notes.append(f'X1 head RGB-D: visible top p90, support assumed at z={floor:.3f}')
                        return shape, sights
            notes.append('RGB estimate: no usable head depth fit for this outline')
        return super()._solve(sights, height, floor, notes)


class X1Host(RobotHost):
    depth = None

    def cameras_now(self, cams=None):
        return self.sensors

    def _to_world(self, cam, xy, *, z=None, pair=None):
        cam = check_cam(cam)
        if np.ndim(xy)==2:
            return [self._to_world(cam, row, z=z, pair=pair) for row in xy]
        camera = self.sensors[cam]
        pixel = spots.pixel_of(xy, camera)
        if z is not None and pair is not None:
            raise TypeError('give z= or pair=, not both')
        if z is not None:
            return spots.on_plane(camera, pixel, float(z), f'plane z = {z}', table_z=self.rig.table_z)
        if pair is not None:
            return spots.from_pair(self.sensors, cam, pixel, pair)
        if cam == 'head' and self.depth is not None:
            return self.depth.spot(pixel)
        return self.scene.surface_spot(cam, pixel)


class X1Observation(RoboDojoSession):
    """Only the input and output boundary differs from the simulator."""
    host_type = X1Host
    def __init__(self, folder):
        super().__init__(Bridge(), {})
        self.folder = folder.resolve()

    def prompt_folder(self):
        return str(self.folder / 'prompts')

    def prompt_variant(self):
        return 'x1'

    def timing_note(self):
        return 'X1 preview uses a fixed observation. The first motion request ends the preview without execution.'

    def open(self, settings, rec, attach):
        self.rec = rec
        self.attach = attach
        # The upstream loader resolves variants beside the base files. Keep both in this run.
        dest = Path(self.prompt_folder())
        dest.mkdir(exist_ok=True)
        for base in (PROMPTS / self.bench).glob('*.md'):
            if '.' not in base.stem:
                shutil.copyfile(base, dest / base.name)
                variant = VARIANTS / f'{base.stem}.{self.prompt_variant()}.md'
                shutil.copyfile(variant, dest / variant.name)
        d = json.loads((self.folder/'observation.json').read_text())
        pictures = {k:np.asarray(Image.open(self.folder/(k+'.png')).convert('RGB')) for k in d['cameras']}
        mm = np.load(self.folder/'head_mm.npy',allow_pickle=False) if 'head_depth' in d else None
        self.install(d, pictures, mm, 0, 0)
        self.perception = True

    def install(self, d, pictures, mm, seq, step):
        # task_card and RobotHost both advance link6 by GRASP_REACH. Express the
        # observed nominal TCP as a virtual flange to avoid counting 145 mm twice.
        arms = {k:ArmReading(np.asarray(v['joints']), slide(np.array(v['tcp']), -GRASP_REACH), v['opening'])
                for k,v in d['arms'].items()}
        snap = Snapshot(seq, arms, pictures, d['instruction'], step=step)
        if self.host is None:
            self.first = snap
            self.host = self.host_type(self.bridge, snap, scene=X1Views(log=self.rec.event),
                                       log=self.rec.event, attach=self.attach, rig=X1_RIG)
        else:
            self.host.snap = self.host.driver.now = snap
        self.host.grasped = {k:v['holding'] for k,v in d['arms'].items()}
        self.host.sensors = {k:Camera.from_cv(k, v['K'], v['T'], 640, 480) for k,v in d['cameras'].items()}
        self.host.depth = HeadDepth(self.host.sensors['head'], mm, d['head_depth']['rect']) if mm is not None else None
        self.rec.state(d['arms'])

    def card(self, settings):
        text, used = super().card(settings)
        rgbd = self.host.depth is not None
        used['camera_calibration'] = 'X1 robot-311-hq RGB-D' if rgbd else 'X1 robot-311-hq RGB'
        if rgbd:
            text += ("\nRegistered head depth is available. robot.to_world('head', (u, v)) "
                     "reads the visible surface directly. Use z= only for a known plane. "
                     "Head-mask measurements estimate top height from depth. Wrist views are RGB.\n")
        else:
            text += "\nRGB-only snapshot. No registered depth is available.\n"
        used['prompt_variant'] = self.prompt_variant()
        used['table_z_m'] = self.host.rig.table_z
        return text, used

    def dispatch(self, name, args, kwargs):
        if name in MOTIONS:
            if name=='goto' and len(args)>1 and args[1] is not None:
                args = (args[0],point_of(args[1]))
            # An offline observation has no follow-up frame or physical controller.
            data = json.dumps(dict(tool=name,args=args,kwargs=kwargs),
                              default=lambda a: a.tolist() if hasattr(a,'tolist') else str(a))
            (self.folder/'intent.json').write_text(data)
            self.bridge.conclude({})
            raise Stop('End of X1 snapshot; no command was sent.')
        return super().dispatch(name,args,kwargs)

    def conclude(self, timeout_s):
        self.bridge.conclude({})
        return self.bridge.verdict


if __name__ == '__main__':
    folder = Path(sys.argv[1]).resolve()
    config = yaml.safe_load(Path('policy/Riemann-RUA/deploy.yml').read_text())
    episode = HarnessEpisode(X1Observation(folder),HarnessSettings.from_config(config),
                             folder/'results',model_config=config)
    episode.run()
    print(episode.rec.dir,episode.end,episode.turns,episode.robot_calls,flush=True)
    if episode.errors:
        raise RuntimeError(episode.errors)
