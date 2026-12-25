"""Explicit flange geometry and native gripper conversion. No device access."""
import numpy as np
from scipy.spatial.transform import Rotation


def finite(value, shape):
    raw=np.asarray(value)
    if raw.dtype.kind not in 'ifu' or raw.shape!=shape:
        raise ValueError(f'Expected numeric shape {shape}')
    a=raw.astype(float)
    if not np.isfinite(a).all():raise ValueError('Non-finite numeric value')
    return a


def matrix_from_pose7(value):
    p=finite(value,(7,));norm=np.linalg.norm(p[3:])
    if abs(norm-1)>1e-3:raise ValueError('Expected unit XYZW quaternion')
    t=np.eye(4);t[:3,:3]=Rotation.from_quat(p[3:]).as_matrix();t[:3,3]=p[:3]
    return t


def matrix_from_pose9(value):
    p=finite(value,(9,));a,b=p[3:6],p[6:9]
    if abs(np.linalg.norm(a)-1)>1e-3 or abs(np.linalg.norm(b)-1)>1e-3 or abs(a@b)>1e-3:
        raise ValueError('Invalid rot6d columns: must be unit and orthogonal')
    # Only correct floating-point drift within the documented tolerance.
    a=a/np.linalg.norm(a);b=b-a*(a@b);b=b/np.linalg.norm(b)
    t=np.eye(4);t[:3,:3]=np.column_stack([a,b,np.cross(a,b)]);t[:3,3]=p[:3]
    return t


def pose9(t):
    return np.r_[t[:3,3],t[:3,0],t[:3,1]].tolist()


def pose7(t):
    return np.r_[t[:3,3],Rotation.from_matrix(t[:3,:3]).as_quat()].tolist()


class FrameMap:
    def __init__(self,config):
        # T_flange_ee: KSystem EE expressed in flange coordinates.
        self.flange_ee=matrix_from_pose7(config['flange_to_ee_xyzw'])
        self.ee_flange=np.linalg.inv(self.flange_ee)
        # T_native_base: KSystem base expressed in the Robot Client native frame.
        self.native_base=matrix_from_pose7(config['base_in_native_xyzw'])

    def observe(self,ee_in_base):
        return pose9(self.native_base @ matrix_from_pose7(ee_in_base) @ self.ee_flange)

    def target(self,flange_in_native):
        return pose7(np.linalg.inv(self.native_base) @ matrix_from_pose9(flange_in_native) @ self.flange_ee)


class GripperMap:
    def __init__(self,config):
        self.native=finite(config['native_values'],(len(config['native_values']),))
        self.opening=finite(config['openings'],(len(config['native_values']),))
        if len(self.native)<2 or not np.all(np.diff(self.native)>0):raise ValueError('Native gripper knots must increase')
        d=np.diff(self.opening)
        if not (np.all(d>0) or np.all(d<0)) or set((self.opening[0],self.opening[-1]))!={0.,1.}:
            raise ValueError('Opening knots must be strictly monotonic from 0 to 1 or 1 to 0')

    def observe(self,value):
        x=float(value)
        if not np.isfinite(x):raise ValueError('Non-finite measured gripper value')
        # Normalize sensor overshoot at the endpoints instead of interrupting
        # a task. Diagnostics retain the original unmodified native reading.
        return float(np.interp(x,self.native,self.opening))

    def target(self,value):
        x=float(value)
        if not np.isfinite(x) or not 0<=x<=1:raise ValueError('Gripper opening must be within [0,1]')
        order=np.argsort(self.opening)
        return float(np.interp(x,self.opening[order],self.native[order]))

    def switch_target(self,value,open_threshold):
        x=float(value)
        if not np.isfinite(x):raise ValueError('Non-finite gripper command')
        if not 0<open_threshold<=1:raise ValueError('Invalid gripper switch point')
        return self.target(1. if x>=open_threshold else 0.)


def plan_block(body,config,robot_info):
    names={'left_arm','right_arm','left_gripper','right_gripper'}
    if not isinstance(body,dict) or set(body)!=names:raise ValueError('Expected exactly four synchronized arrays')
    count=len(body['left_arm'])
    if not 1<=count<=config['max_rows']:raise ValueError('Action block length outside bounds')
    bounds=finite(config['workspace_base_m'],(3,2))
    if np.any(bounds[:,0]>=bounds[:,1]):raise ValueError('Invalid workspace bounds')
    result={};fps=float(config['control_hz'])
    if not 0<fps<=100:raise ValueError('Invalid control_hz')
    for index,side in enumerate(('left','right')):
        rows=finite(body[side+'_arm'],(count,9));grip=finite(body[side+'_gripper'],(count,1))
        mapping=FrameMap(config['arms'][side]);gm=GripperMap(config['grippers'][side])
        old=matrix_from_pose7(robot_info['arms'][index]['ee_xquat_in_base'])
        initial=old.copy()
        targets=[]
        for row in rows:
            p=mapping.target(row);t=matrix_from_pose7(p)
            if np.any(t[:3,3]<bounds[:,0]) or np.any(t[:3,3]>bounds[:,1]):raise ValueError('EE target outside base workspace')
            if np.linalg.norm(t[:3,3]-old[:3,3])>config['max_row_translation_m']:
                raise ValueError('Discontinuous position target')
            if Rotation.from_matrix(old[:3,:3].T@t[:3,:3]).magnitude()>config['max_row_rotation_rad']:
                raise ValueError('Discontinuous orientation target')
            if np.linalg.norm(t[:3,3]-initial[:3,3])>config['max_block_translation_m']:
                raise ValueError('Block displacement outside commissioning bound')
            if Rotation.from_matrix(initial[:3,:3].T@t[:3,:3]).magnitude()>config['max_block_rotation_rad']:
                raise ValueError('Block rotation outside commissioning bound')
            targets.append(p);old=t
        result['xquats_'+str(index)]=targets
        result['gpos_'+str(index)]=[gm.target(x[0]) for x in grip]
        for name in ('rotation_weights','q_ref','force_threshold'):result[name+'_'+str(index)]=[]
    result.update(segment_durations_s=[1/fps]*count,position_frame='base_link',orientation_frame='base_link',
        ik_domain='auto',motion_planning=True,interpolation='linear',execution_policy='enqueue',
        completion_policy='settled',linear_velocity_mps=config['linear_velocity_mps'],
        angular_velocity_rad_s=config['angular_velocity_rad_s'])
    return {'DualFollowXquatTrajectoryReq':result}
