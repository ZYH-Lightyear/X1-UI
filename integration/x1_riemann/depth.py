"""Same-frame head RGB and depth over SSH. No robot-side installation."""
import io
import json
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from cameras import WORLD_FROM_BASE, head_pose, Spot

REMOTE = """
import sys, time, cv2, numpy as np, io
sys.path.insert(0, '/usr/app/python')
import camera_gst as c
r = c.CameraDataClient().subscribe_bundle([c.ResourceKey(t, 0) for t in (
    c.ResourceType.NV12_FULL, c.ResourceType.DEPTH_MAP)])
try:
    seen = set()
    end = time.monotonic() + 15
    while time.monotonic() < end:
        time.sleep(.04)
        try:
            f = r.read_latest()
        except c.CameraGstError:
            continue
        if f is None:
            continue
        try:
            seen.add((f.key().stream_id, f.key().capture_seq))
            if len(seen) < 15:
                continue
            d, full = f.depth(), f.nv12(c.ImageProfile.FULL)
            stamp = full.desc().capture.pair_timestamp_ns
            if stamp != d.desc().source.pair_timestamp_ns:
                continue
            eye = full.left()
            rgb = cv2.cvtColor(np.vstack((eye.y(), eye.uv())), cv2.COLOR_YUV2BGR_NV12)
            ok, data = cv2.imencode('.jpg', rgb)
            if not ok:
                raise RuntimeError('encoding failed')
            k = d.desc().camera
            buf = io.BytesIO()
            np.savez_compressed(buf, jpg=data, mm=d.data(), stamp=stamp,
                                 intrinsics=[k.fx,k.fy,k.cx,k.cy])
            sys.stdout.buffer.write(buf.getvalue())
            break
        finally:
            f.release()
    else:
        raise TimeoutError('no matched head RGB-D')
finally:
    r.close()
"""


def capture():
    cfg = json.loads((Path(__file__).resolve().parent.parent/'x1_skydive/config.json').read_text())['ssh']
    args = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=6']
    if cfg.get('socket'):
        args.extend(['-S', cfg['socket']])
    raw = subprocess.check_output(args+[cfg['host'], 'python3 -'], input=REMOTE.encode(), timeout=25)
    with np.load(io.BytesIO(raw), allow_pickle=False) as packet:
        return {k: packet[k] for k in packet.files}


def rgb(packet):
    return Image.open(io.BytesIO(packet['jpg'].tobytes())).convert('RGB')


def point(packet, joints, uv, size):
    """Input pixel on this RGB resized to size. Pose is for stationary use only."""
    fx, fy, cx, cy = packet['intrinsics']
    h, w = packet['mm'].shape
    u, v = (np.asarray(uv)+.5)*[w/size[0], h/size[1]]-.5
    x, y = round(u), round(v)
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError('Outside depth map')
    z = int(packet['mm'][y,x]) * .001
    if not z:
        raise ValueError('No depth at this pixel')
    p = WORLD_FROM_BASE @ head_pose(joints) @ [(u-cx)*z/fx, (v-cy)*z/fy, z, 1]
    return Spot(tuple(p[:3].tolist()), None)
