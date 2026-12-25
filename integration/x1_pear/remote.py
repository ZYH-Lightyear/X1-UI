"""Executed in memory on the robot via SSH. No installation or service restart.

wire.py is prepended by the workstation. Only the execute operation can write
to Manipulation; observation and camera operations cannot invoke it.
"""
import io
import json
import re
import sys
import time
import zipfile
from pathlib import Path


class Native:
    def __init__(self):
        self.w = WS('127.0.0.1', 8990, path='/manipulation/v1', timeout=2)
        self.w.send_binary(mp_pack({'v': 1, 'type': 'hello', 'token': Path(
            '/userdata/manipulation/token').read_text().strip()}))
        hello = mp_unpack(self.w.recv())
        if hello.get('type') != 'hello':
            raise RuntimeError('Manipulation authentication failed')
        self.boot = hello['server_boot_id']
        self.seq = 0
        self.in_flight = None

    def request(self, method, params=None, write=False, timeout=10):
        self.seq += 1
        seq = str(self.seq)
        self.w.send_binary(mp_pack({'v': 1, 'type': 'call' if write else 'query',
            'server_boot_id': self.boot, 'request_seq': seq,
            'method': method, 'params': params or {}}))
        deadline, accepted, last_ping = time.monotonic() + timeout, None, 0
        while time.monotonic() < deadline:
            if time.monotonic()-last_ping > .5:
                self.w.send_binary(mp_pack({'v': 1, 'type': 'ping', 'server_boot_id': self.boot}))
                last_ping=time.monotonic()
            try:
                reply = mp_unpack(self.w.recv())
            except TimeoutError:
                continue
            if reply.get('server_boot_id') != self.boot:
                raise RuntimeError('Controller restarted; outcome unknown, never replay')
            if reply.get('request_seq') != seq:
                continue
            if reply['type'] == 'rejected' or reply.get('error'):
                raise RuntimeError(str(reply.get('error', reply)))
            if reply['type'] == 'accepted':
                accepted = reply['action_id']
                self.in_flight = accepted
            elif not write and reply['type'] == 'response':
                return reply['result']
            elif write and reply['type'] == 'result':
                if accepted is None or accepted != reply['action_id']:
                    raise RuntimeError('Uncorrelated action result')
                self.in_flight = None
                return {'action_id': accepted, 'result': reply['result']}
        raise TimeoutError('Command timeout; outcome unknown' if write else 'Query timeout')

    def observe(self):
        return {'server_boot_id': self.boot,
                'status': self.request('get_status'),
                'robot_info': self.request('get_robot_info'),
                'robot_monotonic_ns': time.monotonic_ns()}

    def close(self):
        self.w.close()


def healthy(obs):
    s, r = obs['status'], obs['robot_info']
    if not s.get('controller_available') or s.get('actions') or s.get('actions_truncated'):
        raise RuntimeError('Controller unavailable or busy')
    if s.get('hold_requested') or s.get('cancel_requested'):
        raise RuntimeError('Controller hold/cancel active')
    if r.get('sensor_stale', True) or r.get('controller_running', True):
        raise RuntimeError('Stale sensors or active motion')
    valid=r.get('motor_angles_valid', [])
    if r.get('stability_status') != 'stable' or len(valid)!=21 or not all(valid):
        raise RuntimeError('Invalid motors or unstable posture')
    if len(r.get('arms', [])) != 2 or any(
        a.get('faulted', True) or a.get('disabled', True) or a.get('running', True)
        or a.get('servo_active', True) or a.get('teach_mode_enabled', True)
        for a in r['arms']):
        raise RuntimeError('Arm unavailable, busy or in teach mode')


def app_frame():
    limit = 32 * 1024 * 1024
    password = re.search(r'^debug_password\s*=\s*"([^"]*)"', Path(
        '/userdata/ksystem/current/configs/common/runtime.toml').read_text(), re.M).group(1)
    w = WS('127.0.0.1', 8989, timeout=12, max_message_bytes=limit)
    def exchange(seq, kind, payload):
        w.send_binary(mp_pack({'type': kind, 'seq': seq, 'payload': payload}))
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            raw = mp_unpack(w.recv(), max_bytes=limit)
            env, attachments = (raw[0], raw[1:]) if isinstance(raw, list) else (raw, [])
            if env.get('seq') != seq:
                continue
            def hydrate(v):
                if isinstance(v, dict):
                    if set(v) == {'index', 'size'}:
                        data = attachments[v['index']]
                        if len(data) != v['size']: raise ValueError('Attachment size mismatch')
                        return data
                    return {k: hydrate(x) for k, x in v.items()}
                return [hydrate(x) for x in v] if isinstance(v, list) else v
            if kind == 'hello':
                if env['type'] != 'hello_ok': raise RuntimeError('App authentication failed')
                return None
            p = env['payload']
            if not p.get('success'): raise RuntimeError(str(p.get('error')))
            return hydrate(mp_unpack(hydrate(p['data']), max_bytes=limit))
        raise TimeoutError('App capture timeout')
    try:
        exchange(1, 'hello', {'password': password})
        return exchange(2, 'call_service', {
            'path': 'frame_context/capture_synced_raw_frame',
            'data': mp_pack({'require_types': ['HeadImage', 'Depth', 'RobotState'],
                'camera_domains': ['Head'], 'depth_domains': ['Head'],
                'force_head_cam_extrinsic_in_base_link': True})})['frames'][0]
    finally:
        w.close()


def jpeg(y, uv=None):
    import cv2
    import numpy as np
    nv12 = np.vstack((y, uv)) if uv is not None else y
    bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
    ok, data = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok: raise RuntimeError('JPEG encoding failed')
    return data.tobytes()


def npy(a):
    import numpy as np
    b = io.BytesIO()
    np.save(b, a, allow_pickle=False)
    return b.getvalue()


def head_capture():
    import numpy as np
    f = app_frame()
    camera, depth, geo = f['cameras']['head'], f['depth']['head'], f['geometry']['head']
    if not camera['valid'] or not depth['valid'] or not geo['valid']:
        raise RuntimeError('Head frame invalid')
    if camera['frame_id'] != depth['frame_id'] or camera['source_timestamp_ns'] != depth['source_timestamp_ns']:
        raise RuntimeError('Head RGB/depth mismatch')
    if depth['encoding'] != 'float32_m': raise RuntimeError('Unexpected head depth encoding')
    w, h = camera['image_width'], camera['image_height']
    raw = np.frombuffer(f['images']['head']['left_nv12'], np.uint8).reshape(h*3//2, w)
    z = np.frombuffer(f['depth_payload']['head']['depth_data'], '<f4').reshape(depth['height'], depth['width'])
    sx, sy = depth['width']/w, depth['height']/h
    meta = {'camera': camera, 'depth': depth, 'geometry': geo, 'robot': f['robot'],
        'intrinsics_depth': {k: geo[k] * (sx if k in ('fx', 'cx') else sy) for k in ('fx','fy','cx','cy')},
        'depth_unit': 'm', 'projection_convention': 'deployed scaled full-image intrinsics; unvalidated registration',
        'cross_camera_hardware_sync': False}
    return {'head/rgb.jpg': jpeg(raw), 'head/depth.npy': npy(z),
            'head/meta.json': json.dumps(meta).encode()}


def hands_capture():
    import numpy as np
    sys.path.insert(0, '/usr/app/python')
    import camera_gst as c
    files = {}
    for pair, name in ((0, 'right'), (1, 'left')):
        reader = c.CameraDataClient().subscribe_bundle([c.ResourceKey(t, pair) for t in (
            c.ResourceType.NV12_FULL, c.ResourceType.NV12_DEPTH_INPUT, c.ResourceType.DEPTH_MAP)])
        seen, started = set(), time.monotonic()
        try:
            while time.monotonic() - started < 15:
                f = reader.read_latest()
                if f is None:
                    time.sleep(.03)
                    continue
                try:
                    key = f.key()
                    identity = (key.stream_id, key.capture_seq, key.pair_id)
                    seen.add(identity)
                    full = f.nv12(c.ImageProfile.FULL)
                    di = f.nv12(c.ImageProfile.DEPTH_INPUT)
                    d = f.depth()
                    cap, source = full.desc().capture, d.desc().source
                    if len(seen) < 15 or abs(cap.sync_delta_ns) > 2_000_000:
                        continue
                    if cap.pair_timestamp_ns != source.pair_timestamp_ns or cap.pair_timestamp_ns != di.desc().capture.pair_timestamp_ns:
                        continue
                    # SDK arrays alias shared memory: all copies/encoding precede release.
                    p = name + '/'
                    files[p+'rgb.jpg'] = jpeg(full.left().y().copy(), full.left().uv().copy())
                    files[p+'depth_rgb.jpg'] = jpeg(di.left().y().copy(), di.left().uv().copy())
                    depth = d.data().astype(np.float32) * .001
                    files[p+'depth.npy'] = npy(depth)
                    cam = d.desc().camera
                    meta = {'pair_id': pair, 'optical_eye': 'left', 'camera_id': cap.left.camera_id,
                        'stream_id': key.stream_id, 'capture_seq': key.capture_seq,
                        'pair_timestamp_ns': cap.pair_timestamp_ns,
                        'pair_timestamp_mono_ns': cap.pair_timestamp_mono_ns,
                        'sync_delta_ns': cap.sync_delta_ns, 'depth_result_id': d.desc().result_id,
                        'intrinsics_depth': {k: getattr(cam,k) for k in ('fx','fy','cx','cy')},
                        'depth_unit': 'm', 'depth_shape': list(depth.shape),
                        'depth_pixel_image': 'depth_rgb.jpg', 'camera_to_base': None,
                        'cross_camera_hardware_sync': False}
                    files[p+'meta.json'] = json.dumps(meta).encode()
                    break
                finally:
                    f.release()
            else:
                raise TimeoutError(name + ' camera did not produce a warm synchronized frame')
        finally:
            reader.close()
    return files


def archive(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for path, content in files.items(): z.writestr(path, content)
    sys.stdout.buffer.write(out.getvalue())


def main():
    args = json.load(sys.stdin)
    op = args['op']
    if op == 'head': archive(head_capture()); return
    if op == 'hands': archive(hands_capture()); return
    n = Native()
    try:
        if op == 'status': result = n.observe()
        elif op == 'cancel':
            result = n.request('cancel', {'reason':'x1_pear_operator_stop','arm_id':None}, write=True)
        elif op == 'execute':
            before = n.observe()
            healthy(before)
            if before['server_boot_id'] != args['server_boot_id']:
                raise RuntimeError('Observation belongs to a different controller boot')
            for old, new in zip(args['reference_arms'], before['robot_info']['arms']):
                p, q = old['ee_xquat_in_base'], new['ee_xquat_in_base']
                if sum((p[i]-q[i])**2 for i in range(3))**.5 > .005:
                    raise RuntimeError('Pose changed since model observation')
                if abs(sum(p[i]*q[i] for i in range(3,7))) < .999:
                    raise RuntimeError('Orientation changed since model observation')
            allowed = {'XquatMoveReq','DualXquatMoveReq','SetGripperReq'}
            commands = args['commands']
            if not commands or any(len(x)!=1 or next(iter(x)) not in allowed for x in commands):
                raise ValueError('Unsupported command')
            results = []
            try:
                for command in commands:
                    healthy(n.observe())
                    r = n.request('execute_manipulation', command, write=True, timeout=90)
                    results.append(r)
                    if r['result'].get('status') != 0:
                        raise RuntimeError('Action failed: '+json.dumps(r))
            except BaseException:
                # Exclusive task ownership is required: cancel is resource-scoped, not action-scoped.
                if n.in_flight is not None:
                    try: n.request('cancel', {'reason':'x1_pear_execution_failure','arm_id':None}, write=True, timeout=8)
                    except Exception: pass
                raise
            result = {'results':results, 'after':n.observe()}
        else: raise ValueError('Unsupported operation')
        print(json.dumps(result))
    finally:
        n.close()


if __name__ == '__main__': main()
