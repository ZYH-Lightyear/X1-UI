"""Right arm only. Imports are inert; preview never sends robot commands.

The official single-arm calibration uses pendant-taught Home/A/B/C. Calibration
returns collect the official path, then execute short, monitored KSystem IK
segments. This is deliberately NOT a 30 Hz policy servo implementation.
"""
from dataclasses import dataclass
import atexit
import base64
import io
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from roboapi.hardware import ArmConfig, GripperConfig, CameraConfig, ArmPlugin, ComponentPlugin, ComponentOption
from roboapi.errors import ControlNotReady

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from backend import Backend
from geometry import matrix_from_pose9, matrix_from_pose7, pose7, pose9
from transport import Feed, command

DEFAULT = str(ROOT / 'config.json')

@dataclass
class RightArmConfig(ArmConfig):
    type: str = 'x1_right'
    source_config: str = DEFAULT
    @property
    def connection_id(self):return 'robot-106-hq/right/r_link7'

@dataclass
class RightGripperConfig(GripperConfig):
    type: str = 'x1_right'
    source_config: str = DEFAULT
    @property
    def connection_id(self):return 'robot-106-hq/right/gripper'

@dataclass
class RightCameraConfig(CameraConfig):
    type: str = 'x1_right'
    source_config: str = DEFAULT
    @property
    def connection_id(self):return 'robot-106-hq/handcam/pair0/left-eye-camera1'

def configure(option,setup):return option.config_type()
def arm_plugin():return ArmPlugin(options=(ComponentOption('X1 right arm',RightArmConfig),),create=RightArm,create_feedback=RightFeedback,configure=configure)
def gripper_plugin():return ComponentPlugin(options=(ComponentOption('X1 right gripper',RightGripperConfig),),create=RightGripper,configure=configure)
def camera_plugin():return ComponentPlugin(options=(ComponentOption('X1 right wrist camera',RightCameraConfig),),create=RightCamera,configure=configure)

_hubs={}
_lock=threading.Lock()

def hub(path):
    with _lock:
        key=str(Path(path).resolve())
        if key not in _hubs:_hubs[key]=Hub(key)
        return _hubs[key]

class Hub:
    def __init__(self,path):
        config=json.loads(Path(path).read_text())
        config.update(camera_output_width=1280,camera_transport_fps=10)
        self.backend=Backend(config,ROOT/'runtime/single-right/feedback')
        self.lock=threading.Lock();self.started=False
        atexit.register(self.backend.close)

    def start(self):
        with self.lock:
            if self.started:return
            self.started=True
            b=self.backend
            for name,mode,pairs,hand in [('state','state',None,False),('hands','cameras',{'right':0},True)]:
                def error(message,name=name):
                    with b.lock:b.errors[name]=message
                b.feeds.append(Feed(command(b.config,mode,pairs,hand),b.update,error))

    def current(self):return self.backend.current()

    def wait_state(self):
        self.start();deadline=time.monotonic()+8
        while True:
            try:return self.current()
            except RuntimeError:
                if time.monotonic()>deadline:raise
                time.sleep(.05)

    def device(self):
        c=self.backend.config
        return {'machine_id':c['machine_id'],'model_digest':c['expected_model_digest'],
                'arm_id':1,'flange_frame':'r_link7','geometry':c['arms']['right']}

    def pose(self,data=None):
        d=self.current() if data is None else data
        t=matrix_from_pose9(self.backend.frame_maps['right'].observe(d['robot_info']['arms'][1]['ee_xquat_in_base']))
        p=pose7(t)
        return np.array(p[:3]+[p[6]]+p[3:6]) # SDK WXYZ, KSystem XYZW

class RightFeedback:
    live=False
    last_error=None
    def __init__(self,cfg):self.cfg=cfg;self.hub=hub(cfg.source_config)
    def connect(self):self.hub.wait_state();self.live=True;self.last_error=None
    def disconnect(self):self.live=False
    def validate_device(self,device):
        if device!=self.hub.device():raise ValueError('Right-arm identity or flange geometry changed')
    def snapshot(self):
        if not self.live:raise ControlNotReady('Right feedback is disconnected')
        d=self.hub.current();i=d['robot_info'];a=i['arms'][1]
        return {'pose':self.hub.pose(d).tolist(),'timestamp':int(i['sample_timestamp_ns'])/1e9,
                'device':self.hub.device(),'has_errors':bool(a['faulted'] or a['disabled'] or i['sensor_stale'] or i['controller_running'] or any(x['running'] for x in i['arms']))}

class RightArm:
    live=False
    last_error=None
    def __init__(self,cfg,tool):
        self.cfg=cfg;self.hub=hub(cfg.source_config);self.pending=[];self.returner=None
    def check_motion_ready(self):
        # A separate reviewed physical return path is required. Preview/recording
        # do not require it, and no broad policy control is silently enabled.
        permit=ROOT/'runtime/single-right/return-permit.json'
        if list((ROOT/'runtime/single-right/returns').glob('*/unknown-motion.json')):raise ControlNotReady('A previous right-arm return failed; inspect and resolve its record first')
        if not permit.exists():raise ControlNotReady('右臂单臂预览已连接；先确定水平参考面和接触点，再准备标定回程。')
        p=json.loads(permit.read_text())
        if p.get('arm_id')!=1 or not time.time()<p.get('expires_at',0):raise ControlNotReady('Right calibration return permit expired')
        self.hub.wait_state()
    def connect(self,*,calibration=False):
        if not calibration:raise ControlNotReady('当前只开放右臂标定，不开放策略运行或夹爪初始化。')
        self.check_motion_ready()
        from .returns import ReturnPath
        self.returner=ReturnPath(self.hub);self.pending=[];self.live=True;self.last_error=None
    def disconnect(self):
        self.live=False;self.pending=[]
        if self.returner:self.returner.stop()
        self.returner=None
    def get_joints(self):return np.array(self.hub.current()['robot_info']['arms'][1]['qpos'])
    def get_eef_pose(self):
        if self.pending:
            targets,self.pending=self.pending,[]
            try:self.returner.execute(targets)
            except Exception as e:self.live=False;self.last_error=str(e);raise
        return self.hub.pose()
    def servo_pose(self,pose7,twist=None,*,position_only=False):
        if not self.live or not position_only:raise ControlNotReady('Only an explicit calibration return is supported')
        p=np.asarray(pose7,dtype=float)
        if p.shape!=(7,) or not np.isfinite(p).all() or abs(np.linalg.norm(p[3:])-1)>1e-3:raise ValueError('Invalid target pose')
        if len(self.pending)>=1200:raise ValueError('Calibration return path too long')
        self.pending.append(p.tolist())
    def validate_calibration(self,device):RightFeedback(self.cfg).validate_device(device)
    def recover(self,should_stop=None):raise ControlNotReady('No automatic reset or recovery; inspect KSystem Host')

class RightGripper:
    live=False
    last_error=None
    def __init__(self,cfg):self.hub=hub(cfg.source_config)
    def connect(self):raise ControlNotReady('Gripper initialization is outside the current plane-teaching step')
    def disconnect(self):self.live=False
    def get_ratio(self):
        b=self.hub.backend
        return b.grippers['right'].observe(b.current()['robot_info']['arms'][1]['gripper_angle'])
    def set_ratio(self,ratio):raise ControlNotReady('Right gripper endpoints have not been commissioned')
    def move_blocking(self,ratio,should_stop=None):self.set_ratio(ratio)
    def recover(self):raise ControlNotReady('Automatic gripper recovery is unavailable')

class RightCamera:
    live=False
    last_error=None
    def __init__(self,cfg):self.cfg=cfg;self.hub=hub(cfg.source_config);self.cached_key=None;self.cached=None
    def connect(self):
        self.hub.start();deadline=time.monotonic()+8
        while True:
            try:self.read();self.live=True;self.last_error=None;return
            except RuntimeError:
                if time.monotonic()>deadline:raise
                time.sleep(.05)
    def disconnect(self):self.live=False
    def _frame(self):
        b=self.hub.backend
        with b.lock:
            if 'right' not in b.images:raise RuntimeError('Waiting for right wrist camera')
            f,received=b.images['right']
        if f['pair_id']!=0 or f['camera_id']!=1:raise RuntimeError('Right wrist camera identity changed')
        captured=received-f['source_age_s'];age=time.monotonic()-captured
        if not 0<=age<=self.cfg.stale_after_s:raise RuntimeError('Right wrist image is stale')
        return f,age,captured
    def read(self):
        f,age,_=self._frame();key=(f['stream_id'],f['capture_seq'])
        if key!=self.cached_key:
            img=Image.open(io.BytesIO(base64.b64decode(f['image'].split(',',1)[1]))).convert('RGB')
            self.cached=np.asarray(img);self.cached_key=key
        if self.cached.shape!=(720,1280,3):raise RuntimeError('Expected native 1280x720 right wrist image')
        return self.cached,age
    def read_after(self,after,timeout_s,should_stop=None):
        deadline=time.monotonic()+timeout_s
        while True:
            if should_stop is not None and should_stop():return None
            _,_,captured=self._frame()
            if after is None or captured>after:return self.read()
            if time.monotonic()>=deadline:raise RuntimeError('No fresh right wrist image')
            time.sleep(.01)
