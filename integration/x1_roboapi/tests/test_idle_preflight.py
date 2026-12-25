"""Adapter preflight must not replace the native planner's stability policy."""
import copy
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(HERE),str(HERE.parent/'x1_pear/vendor')]
from native import check_idle


class IdlePreflightTests(unittest.TestCase):
    def setUp(self):
        self.status={'controller_available':True,'actions':[]}
        self.info={'sensor_stale':False,'controller_running':False,
            'stability_status':'warning','stability_margin_m':.09928,
            'stability_stop_margin_m':.06,'motor_angles_valid':[True]*21,
            'arms':[{k:False for k in ('faulted','running','servo_active','teach_mode_enabled','disabled')} for _ in range(2)]}

    def test_warning_does_not_block_native_planning(self):
        check_idle(self.status,self.info)

    def test_stale_moving_faulted_and_disabled_remain_rejected(self):
        for key in ('sensor_stale','controller_running'):
            info=copy.deepcopy(self.info);info[key]=True
            with self.assertRaises(RuntimeError):check_idle(self.status,info)
        for key in ('faulted','disabled'):
            info=copy.deepcopy(self.info);info['arms'][0][key]=True
            with self.assertRaises(RuntimeError):check_idle(self.status,info)


if __name__=='__main__':unittest.main()
