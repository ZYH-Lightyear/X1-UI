"""Reject incomplete commissioning before any motion-capable service starts."""
import math
from geometry import FrameMap,GripperMap,finite


def validate(c,allow_motion=False):
    for key in ('state_max_age_s','camera_max_age_s','max_observation_skew_s','control_hz',
                'max_row_translation_m','max_row_rotation_rad','max_block_translation_m',
                'max_block_rotation_rad','linear_velocity_mps','angular_velocity_rad_s'):
        value=c[key]
        if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
            raise ValueError('Invalid positive setting: '+key)
    if type(c['max_rows']) is not int or not 1<=c['max_rows']<=120:raise ValueError('Invalid max_rows')
    if c['control_hz']!=30:raise ValueError('Official dual calibration/policy contract uses 30 Hz')
    if set(c['camera_pairs']['head'])!={'ego'} or set(c['camera_pairs']['hands'])!={'left','right'}:
        raise ValueError('Three named camera feeds are required')
    for side in ('left','right'):FrameMap(c['arms'][side]);GripperMap(c['grippers'][side])
    for key in ('geometry_verified','gripper_mapping_verified','camera_mapping_verified'):
        if type(c[key]) is not bool:raise ValueError('Verification settings must be booleans')
        if allow_motion and not c[key]:raise ValueError('Commissioning incomplete: '+key)
    if allow_motion and not c.get('expected_model_digest'):
        raise ValueError('Commissioning incomplete: expected_model_digest')
    if c['workspace_base_m'] is not None:
        b=finite(c['workspace_base_m'],(3,2))
        if (b[:,0]>=b[:,1]).any():raise ValueError('Invalid workspace')
    elif allow_motion:raise ValueError('Commissioning incomplete: workspace_base_m')
    allowed={'PresetWholeBodyMoveReq','EnableArmReq','DisableArmReq'}
    for op in ('start','home','stop'):
        recipe=c['lifecycle'][op]
        if not recipe:
            if allow_motion:raise ValueError('Commissioning incomplete: lifecycle.'+op)
            continue
        if not isinstance(recipe,list):raise ValueError('Lifecycle recipe must be a list')
        for command in recipe:
            if command.get('method')!='execute_manipulation' or len(command.get('params',{}))!=1:
                raise ValueError('Invalid lifecycle command')
            if next(iter(command['params'])) not in allowed:raise ValueError('Unsupported lifecycle variant')
        variants=[next(iter(command['params'])) for command in recipe]
        if op in ('start','home') and 'PresetWholeBodyMoveReq' not in variants:raise ValueError('Home preset missing')
        if op=='stop' and (variants[-1]!='DisableArmReq' or 'PresetWholeBodyMoveReq' not in variants[:-1]):
            raise ValueError('Stop must fold before releasing controller ownership')
