#!/usr/bin/env python3
"""Offline projection from a saved RGB-D capture. Does not connect to a robot."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


def project(folder,u,v,base=False):
    folder=Path(folder)
    m=json.loads((folder/'meta.json').read_text())
    depth=np.load(folder/'depth.npy',allow_pickle=False)
    if depth.ndim!=2 or not (0<=u<depth.shape[1] and 0<=v<depth.shape[0]):
        raise ValueError('Pixel must lie in the depth grid')
    z=float(depth[v,u])
    if not math.isfinite(z) or z<=0:raise ValueError('Invalid depth; no interpolation or invented point')
    k=m['intrinsics_depth']
    xyz=[(u-k['cx'])*z/k['fx'],(v-k['cy'])*z/k['fy'],z]
    result={'depth_pixel':[u,v],'camera_optical_xyz_m':xyz,
            'axes':'X right, Y down, Z forward','accuracy_validated':False}
    if base:
        g=m.get('geometry')
        if not g or not g.get('valid'):raise ValueError('No validated dynamic camera-to-base transform in this capture')
        c,d,r=m['camera'],m['depth'],m['robot']
        if (not r.get('valid') or r.get('stale') or r.get('sensor_stale') or
            c['source_timestamp_ns']!=d['source_timestamp_ns'] or
            c['calibration']['head_angles']['sample_timestamp_ns']!=r['source_timestamp_ns']):
            raise ValueError('Geometry/state sample association failed')
        rot,t=g['camera_to_base_rotation'],g['camera_to_base_translation']
        result['base_link_xyz_m']=[sum(rot[3*i+j]*xyz[j] for j in range(3))+t[i] for i in range(3)]
        result['warning']='Head only: deployed resize convention; external calibration and dynamic alignment not validated. Not an executable target.'
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('camera_dir');p.add_argument('u',type=int);p.add_argument('v',type=int);p.add_argument('--base',action='store_true')
    a=p.parse_args();print(json.dumps(project(a.camera_dir,a.u,a.v,a.base),ensure_ascii=False,indent=2))
