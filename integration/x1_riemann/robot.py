"""X1 subset of Riemann's Robot API. New instances preview commands by default."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image, ImageDraw

import depth
from cameras import CAL, base_arm, cameras, from_pose, locate
from frames import grasp_goal
from observe import observe_rgbd

from x1_codec import (ARMS, ANGULAR_RAD_S, EE_GRASP, LINEAR_MPS, move_request, read_arm)


ROOT = Path(__file__).resolve().parent.parent


def camera_name(name):
    return name + '_wrist' if name in ARMS else name


def grip_request(arm, opening):
    value = float({'open': 1, 'close': 0}.get(opening, opening))
    if not 0 <= value <= 1:
        raise ValueError('Expected open, close, or 0..1')
    return {'SetGripperReq': dict(arm_id=ARMS.index(arm), angle=100*value, delta_angle=None,
                                   max_current=None, timeout=3., check=True)}


def did_execute(packet, result):
    # KSystem gripper commands finish without generating trajectory IDs.
    if 'SetGripperReq' in packet:
        if result.get('stage') == 'completed' and result.get('status') == 0:
            return True
        if any(r.get('actual_position') is not None and r.get('stage') == 'completed'
               for r in result.get('resources', [])):
            return True
        return None
    return bool(result['execution_ids']) if 'execution_ids' in result else None


class OperatorStop(Exception):
    """KSystem reported hold or cancellation."""


class X1Robot:
    """One snapshot per observation. A live connection is opt-in and has a heartbeat."""
    def __init__(self, *, live=False, sample=None, task=''):
        self.channel = None
        self.cancel_channel = None
        self.replay = sample is not None
        self.task = task
        if sample is not None and live:
            raise ValueError('Replay is read-only')
        self.refresh(sample)
        self.start = self.state()
        if live:
            for sub in ('x1_skydive', 'x1_roboapi', 'x1_pear/vendor'):
                sys.path.insert(0, str(ROOT/sub))
            from direct import Channel, credentials
            cfg = json.loads((ROOT/'x1_skydive/config.json').read_text())
            if cfg['machine_id'] != CAL['machine_id']:
                raise ValueError('Camera calibration belongs to another X1')
            auth = credentials(cfg)
            self.channel = Channel(*auth, 'action', cfg)
            try:
                self.cancel_channel = Channel(*auth, 'stop', cfg)
                if self.cancel_channel.boot != self.channel.boot:
                    raise RuntimeError('Controller restarted while connecting')
            except BaseException:
                self.close()
                raise

    def close(self):
        for channel in (self.channel, self.cancel_channel):
            if channel:
                channel.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def refresh(self, sample=None, *, rgbd=True):
        if self.replay and sample is None:
            raise ValueError('Replay requires a saved sample')
        if self.channel is not None and sample is not None:
            raise ValueError('Cannot replace live observations with replay data')
        if sample is None:
            if not rgbd:
                raise ValueError('X1 observations require head RGB-D')
            self.images, self.obs, self.depth = observe_rgbd()
        else:
            self.images, self.obs = sample[:2]
            self.depth = sample[2] if len(sample) == 3 else None
        self.camera_joints = tuple(self.obs['joints'])
        self.cams = cameras(self.images, self.obs, self.depth)

    def state(self):
        return NS(**{k: read_arm(v['base_T_ee_xyz_m_xyzw'], v['opening'], v['grasped'])
                     for k, v in self.obs['arms'].items()})

    def image(self, cam='head'):
        return np.asarray(self.images[camera_name(cam)])

    def camera(self, cam='head'):
        return self.cams[camera_name(cam)]

    def look(self, cams='head', *, marks=(), crop=None, zoom=1, grid=False, tile=False):
        if cams == 'all':
            cams = list(self.images)
        if not isinstance(cams, str):
            pics = [self.look(c, marks=marks, crop=crop, zoom=zoom, grid=grid) for c in cams]
            if not tile:
                return pics
            joined = Image.new('RGB', (sum(p.width for p in pics), max(p.height for p in pics)))
            pos = 0
            for p in pics:
                joined.paste(p, (pos, 0))
                pos += p.width
            return joined
        im = self.images[camera_name(cams)].copy()
        draw = ImageDraw.Draw(im, 'RGBA')
        if grid:
            x0,y0,x1,y1 = crop or (0,0,*im.size)
            step = 20 if crop else 40
            for x in range(x0+(-x0)%step,x1,step):
                draw.line((x,y0,x,y1), fill=(20,210,255,125))
                draw.text((x+1,y0),str(x), fill='white',stroke_width=1,stroke_fill='black')
            for y in range(y0+(-y0)%step,y1,step):
                draw.line((x0,y,x1,y), fill=(255,188,20,125))
                draw.text((x0,y+1),str(y), fill='white',stroke_width=1,stroke_fill='black')
        for x, y, *label in marks:
            if x == 'world':
                pixel = self.to_pixel(y, cams)
                if pixel is None:
                    continue
                x,y = pixel
            draw.ellipse((x-5, y-5, x+5, y+5), outline='lime', width=2)
            if label:
                draw.text((x+6, y), str(label[0]), fill='lime')
        if crop is not None:
            im = im.crop(crop)
        return im.resize((round(im.width*zoom), round(im.height*zoom))) if zoom != 1 else im

    def find(self, cam, *, at):
        """Pixel-seeded contiguous RGB region only. No language segmentation."""
        import cv2
        a = self.image(cam)
        x, y = (round(i) for i in at)
        mask = np.zeros((a.shape[0]+2, a.shape[1]+2), np.uint8)
        flags = cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | 4
        _, _, _, (u,v,w,h) = cv2.floodFill(a.copy(), mask, (x,y), 0, (45,)*3, (45,)*3, flags)
        region = mask[1:-1,1:-1].astype(bool)
        yy, xx = np.nonzero(region)
        return [NS(cam=cam, centroid=(float(xx.mean()),float(yy.mean())), box=(u,v,u+w,v+h),
                   mask=region, area=int(region.sum()))]

    def to_pixel(self, xyz, cam='head'):
        c = self.camera(cam)
        p = c.project(tuple(xyz))
        if p and all(0 <= x < n for x,n in zip(p,c.size)):
            return p
        return None

    def to_world(self, cam, xy, *, z=None):
        """Head depth by default. A supplied z explicitly requests a known plane."""
        if z is not None:
            return locate(self.camera(cam), xy, z=z)
        if cam != 'head':
            raise ValueError('Wrist views are RGB only. Use head pixels for depth.')
        if self.depth is None:
            raise ValueError('This snapshot has no head depth map')
        return depth.point(self.depth, self.camera_joints, xy, self.images['head'].size)

    def measure(self, target, *, z=None):
        """Surface point, not a complete 3D bounding box."""
        cam, xy = (target.cam, target.centroid) if hasattr(target, 'centroid') else target
        spot = self.to_world(cam, xy, z=z)
        return NS(center=spot.xyz, source='head_depth' if z is None else 'plane', pixel=xy, cam=cam)

    def sync_state(self):
        """Use current KSystem feedback, not an older monitor sample, for the live snapshot."""
        with self.channel.lock:
            status = self.channel.client.request('get_status')
            info = self.channel.client.request('get_robot_info')
        if status['hold_requested'] or status['cancel_requested']:
            raise OperatorStop('KSystem hold/cancel')
        self.obs['joints'] = info['motor_angles_rad']
        for name, a in zip(ARMS, info['arms']):
            self.obs['arms'][name].update(base_T_ee_xyz_m_xyzw=a['ee_xquat_in_base'],
                                          opening=a['gripper_angle']/100, grasped=a['grasped'])
        self.camera_joints = tuple(self.obs['joints'])
        self.cams = cameras(self.images, self.obs, self.depth)
        return status

    def _send(self, arm, build, dry_run):
        idx = ARMS.index(arm)
        if self.channel is None or dry_run:
            q = self.obs['joints']
            packet = build(getattr(self.state(), arm), base_arm(q), q[idx*8:idx*8+7])
            return NS(executed=False, request=packet, reached=None, ok=None)
        from native import DispatchRejected
        with self.channel.lock:
            client = self.channel.client
            status = client.request('get_status')
            if status['hold_requested'] or status['cancel_requested']:
                raise OperatorStop('KSystem hold/cancel')
            info = client.request('get_robot_info')
            a = info['arms'][idx]
            state = read_arm(a['ee_xquat_in_base'], a['gripper_angle']/100, a['grasped'])
            packet = build(state, from_pose(info['arm_base_xquat_in_base']), a['qpos'])
            try:
                receipt = client.request('execute_manipulation', packet, write=True, timeout=90)
            except DispatchRejected as exc:
                return NS(executed=False, ok=False, reached=False, rejected=str(exc), request=packet)
            except (KeyboardInterrupt, Exception):
                # A lost result cannot be replayed. Cancel via the independent session.
                self.cancel_channel.request('cancel', {'reason':'riemann_user_stop', 'arm_id':idx},
                    write=True, expected_boot=self.channel.boot, timeout=3)
                raise
            feedback = client.request('get_robot_info')
            after = feedback['arms'][idx]
        measured = read_arm(after['ee_xquat_in_base'], after['gripper_angle']/100, after['grasped'])
        result = receipt['result']
        resources = result.get('resources', [])
        measured.request = packet
        measured.executed = did_execute(packet, result)
        measured.receipt = receipt
        targets = [r['target_reached'] for r in resources if r.get('target_reached') is not None]
        measured.reached = all(targets) if targets else None
        measured.ok = result['status'] == 0 and not any(
            r.get('status') or r.get('stopped_by_force') for r in resources)
        self.obs['joints'] = feedback['motor_angles_rad']
        self.obs['arms'][arm].update(base_T_ee_xyz_m_xyzw=after['ee_xquat_in_base'],
                                     opening=measured.opening, grasped=measured.holding)
        return measured

    def gripper(self, arm, opening, *, dry_run=False):
        return self._send(arm, lambda *_: grip_request(arm, opening), dry_run)

    def goto(self, arm, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None,
             path='auto', dry_run=False):
        if path not in ('line', 'auto'):
            raise ValueError('Only linear KSystem planning is supported')
        def build(state, base, q):
            point = np.array(state.at if xyz is None else tuple(xyz), dtype=float)
            if by is not None:
                point += by
            angles = [old if new is None else new for old,new in zip(state.angles,(pitch,yaw,roll))]
            packet = move_request(arm, grasp_goal(point, *angles), base, q)
            if grip is not None:
                packet['XquatMoveReq']['gpos'] = [grip_request(arm, grip)['SetGripperReq']['angle']]
            return packet
        return self._send(arm, build, dry_run)

    def home(self, arm='both', *, dry_run=False):
        out = {}
        for side in ARMS if arm == 'both' else (arm,):
            start = getattr(self.start, side)
            pitch, yaw, roll = start.angles
            out[side] = self.goto(side, start.at, pitch=pitch, yaw=yaw, roll=roll, dry_run=dry_run)
            if out[side].ok is False:
                break
        return out
