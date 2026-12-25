"""Run through SSH in memory. state/cameras modes never write to control APIs."""
import argparse
import base64
import json
import sys
import time


def emit(data):print(json.dumps(data,separators=(',',':'),allow_nan=False),flush=True)


def capture_age_seconds(capture_ns):
    return (time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)-capture_ns)/1e9


def state(session_id=None,session_boot=None):
    from native import Native
    n=Native(session_id,session_boot)
    try:
        profile=n.request('get_teleop_profile')
        status={};next_status=0
        while True:
            if time.monotonic()>next_status:status=n.request('get_status');next_status=time.monotonic()+.5
            info=n.request('get_robot_info')
            emit({'kind':'state','server_boot_id':n.boot,'client_session_id':n.hello.get('client_session_id'),'machine_id':n.hello['info']['machine_id'],
                  'model_name':profile['model_name'],'model_digest':profile['model_digest'],'robot_info':info,'status':status,
                  'robot_monotonic_ns':time.monotonic_ns()})
            time.sleep(.05)
    finally:n.close()


def cameras(pairs,width=640,fps=5.5):
    import cv2
    import numpy as np
    sys.path.insert(0,'/usr/app/python')
    import camera_gst as c
    readers={};seen={};previous={};last_emit={}
    try:
        for name,pair in pairs.items():
            readers[name]=c.CameraDataClient().subscribe_bundle([c.ResourceKey(c.ResourceType.NV12_FULL,pair)])
            seen[name]=0;previous[name]=None;last_emit[name]=0
        while True:
            for name,reader in readers.items():
                frame=reader.read_latest()
                if frame is None:continue
                try:
                    k=frame.key();identity=(k.stream_id,k.capture_seq,k.pair_id)
                    if identity==previous[name]:continue
                    previous[name]=identity;seen[name]+=1
                    full=frame.nv12(c.ImageProfile.FULL);cap=full.desc().capture
                    # camera_gst capture timestamps use CLOCK_MONOTONIC_RAW.
                    # Python monotonic() uses CLOCK_MONOTONIC on this Linux board;
                    # its NTP adjustment differs by seconds after long uptime.
                    age=capture_age_seconds(cap.pair_timestamp_mono_ns)
                    if seen[name]<15 or abs(cap.sync_delta_ns)>2_000_000 or not 0<=age<.5:continue
                    if time.monotonic()-last_emit[name]<1/fps:continue
                    eye=full.left();nv12=np.vstack((eye.y(),eye.uv()))
                    bgr=cv2.cvtColor(nv12,cv2.COLOR_YUV2BGR_NV12)
                    source_shape=list(bgr.shape[:2])
                    if width!=bgr.shape[1]:
                        height=max(1,round(bgr.shape[0]*width/bgr.shape[1]))
                        bgr=cv2.resize(bgr,(width,height),interpolation=cv2.INTER_AREA)
                    ok,jpeg=cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,80])
                    if not ok:raise RuntimeError('JPEG encoding failed')
                    age=capture_age_seconds(cap.pair_timestamp_mono_ns)
                    if not 0<=age<.5:continue
                    emit({'kind':'camera','name':name,'pair_id':k.pair_id,'stream_id':k.stream_id,
                        'capture_seq':k.capture_seq,'pair_timestamp_ns':cap.pair_timestamp_ns,
                        'pair_timestamp_mono_ns':cap.pair_timestamp_mono_ns,'source_age_s':age,
                        'capture_clock':'CLOCK_MONOTONIC_RAW',
                        'sync_delta_ns':cap.sync_delta_ns,'camera_id':cap.left.camera_id,
                        'source_shape_hw':source_shape,'output_shape_hw':list(bgr.shape[:2]),
                        'image':'data:image/jpeg;base64,'+base64.b64encode(jpeg).decode()})
                    last_emit[name]=time.monotonic()
                finally:frame.release()
            time.sleep(.01)
    finally:
        for reader in readers.values():reader.close()


def rpc(allow_write):
    from native import Native,check_idle
    args=json.load(sys.stdin);method=args['method'];write=args.get('write',False)
    if write and not allow_write:raise RuntimeError('Worker motion authorization absent')
    if not write and method not in {'get_robot_info','get_status','get_presets','get_robot_parameters','get_teleop_profile'}:
        raise ValueError('Unsupported query')
    if write and method not in {'execute_manipulation','cancel'}:raise ValueError('Unsupported control method')
    n=Native()
    try:
        if write:
            if args.get('expected_boot')!=n.boot:raise RuntimeError('Controller identity changed')
            if method=='execute_manipulation':
                allowed={'DualFollowXquatTrajectoryReq','PresetWholeBodyMoveReq','EnableArmReq','DisableArmReq'}
                params=args['params']
                if len(params)!=1 or next(iter(params)) not in allowed:raise ValueError('Unsupported manipulation variant')
                check_idle(n.request('get_status'),n.request('get_robot_info'),require_enabled='EnableArmReq' not in params)
        result=n.request(method,args.get('params'),write=write,timeout=args.get('timeout',20),emit=emit)
        emit({'event':'result','data':result,'server_boot_id':n.boot})
    finally:n.close()


def rpc_stream(channel,session_id=None,session_boot=None):
    """One native session for the lifetime of this worker. Never replay calls."""
    import select
    from native import Native,check_idle,DispatchRejected
    try:
        n=Native(session_id,session_boot) if session_id else Native()
    except RuntimeError as exc:
        # A clean shutdown can invalidate the saved handle. Only retry the
        # initial hello, before accepting any commands. Never retry writes.
        if not session_id or str(exc) != "Controller connection rejected: session_expired":
            raise
        n=Native()
    try:
        emit({'event':'ready','server_boot_id':n.boot,'channel':channel,'client_session_id':getattr(n,'hello',{}).get('client_session_id')})
        last_ping=0
        while True:
            readable,_,_=select.select([sys.stdin],[],[],.25)
            if not readable:
                if time.monotonic()-last_ping>=.5:
                    # Drain heartbeat replies using the regular correlated query
                    # reader; no unbounded accumulation of pong frames.
                    n.request('get_status',timeout=3)
                    emit({'event':'heartbeat','server_boot_id':n.boot})
                    last_ping=time.monotonic()
                continue
            line=sys.stdin.readline()
            if not line:break
            args=json.loads(line)
            if args.get('close'):break
            ident=args['id'];method=args['method'];write=args.get('write',False)
            def event(value):emit(dict(value,id=ident,server_boot_id=n.boot))
            try:
                if write:
                    expected='cancel' if channel=='stop' else 'execute_manipulation'
                    if method!=expected:raise ValueError('Method not permitted on '+channel+' channel')
                    if args.get('expected_boot')!=n.boot:raise RuntimeError('Controller identity changed')
                    if method=='execute_manipulation':
                        params=args['params']
                        allowed={'DualFollowXquatTrajectoryReq','PresetWholeBodyMoveReq','EnableArmReq','DisableArmReq'}
                        if len(params)!=1 or next(iter(params)) not in allowed:raise ValueError('Unsupported manipulation variant')
                        status = n.request('get_status')
                        info = n.request('get_robot_info')
                        try:
                            check_idle(status,info,require_enabled='EnableArmReq' not in params)
                        except RuntimeError as exc:
                            raise DispatchRejected(str(exc)) from exc
                        if args.get('confirm_dispatch'):
                            # The parent may have received Stop during the two reads.
                            event({'event':'preflight_ok'})
                            readable,_,_=select.select([sys.stdin],[],[],1.0)
                            if not readable:
                                raise TimeoutError('Dispatch permission expired before write')
                            permission=json.loads(sys.stdin.readline())
                            if permission.get('id')!=ident or permission.get('boot')!=n.boot:
                                raise RuntimeError('Mismatched dispatch permission')
                            if permission.get('commit') is not True:
                                raise DispatchRejected('Withdrawn before native dispatch')
                elif method not in {'get_robot_info','get_status','get_presets','get_robot_parameters','get_teleop_profile'}:
                    raise ValueError('Unsupported query')
                result=n.request(method,args.get('params'),write=write,timeout=args.get('timeout',20),emit=event)
                event({'event':'result','data':result,'server_boot_id':n.boot})
                last_ping=time.monotonic()
            except DispatchRejected as e:
                event({'event':'not_executed','reason':str(e)})
                last_ping=time.monotonic()
            except Exception as e:
                event({'event':'error','error':str(e)})
                # A timeout can leave a native request in flight. Do not reuse
                # or reconnect this channel, and never resend its payload.
                break
    finally:n.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['state','cameras','rpc','rpc-stream']);p.add_argument('--pairs',default='{}');p.add_argument('--allow-write',action='store_true')
    p.add_argument('--channel',choices=['action','stop'],default='action')
    p.add_argument('--session-id');p.add_argument('--session-boot')
    p.add_argument('--camera-width',type=int,default=640);p.add_argument('--camera-fps',type=float,default=5.5)
    a=p.parse_args()
    try:
        if a.mode=='state':state(a.session_id,a.session_boot)
        elif a.mode=='rpc-stream':
            if not a.allow_write:raise RuntimeError('Persistent control authorization absent')
            rpc_stream(a.channel,a.session_id,a.session_boot)
        elif a.mode=='cameras':
            if not 1<=a.camera_width<=1280 or not 0<a.camera_fps<=30:raise ValueError('Invalid camera transport settings')
            cameras(json.loads(a.pairs),a.camera_width,a.camera_fps)
        else:rpc(a.allow_write)
    except Exception as e:
        emit({'event':'error','error':str(e)});raise SystemExit(1)
