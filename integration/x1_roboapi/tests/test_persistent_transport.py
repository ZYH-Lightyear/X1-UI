"""Local subprocess / fake-native tests. These never connect to a robot."""
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch,MagicMock

HERE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(HERE),str(HERE.parent/'x1_pear/vendor')]
from transport import RPCStream,ControlChannels,NotExecuted
from native import Native
from wire import mp_pack


class PersistentTransportTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.streams=[]
    def tearDown(self):
        for s in self.streams:s.close()
        self.tmp.cleanup()

    def stream(self,channel,fail=False):
        source=f'''
import sys,time,json,os
from pathlib import Path
sys.path[:0]={[str(HERE),str(HERE.parent/'x1_pear/vendor')]!r}
import native,worker
root=Path({str(self.root)!r})
class FakeNative:
 def __init__(self):
  self.boot='test-boot'
  with (root/'opens').open('a') as f:f.write({channel!r}+'\\n')
 def request(self,method,params=None,write=False,timeout=10,emit=None):
  if {fail!r}:os._exit(3)
  if method=='execute_manipulation':
   emit({{'event':'accepted','action_id':'1','server_boot_id':self.boot}})
   (root/'active').write_text('yes')
   while not (root/'cancelled').exists():time.sleep(.01)
   return {{'action_id':'1','result':{{'status':2}},'server_boot_id':self.boot}}
  if method=='cancel':(root/'cancelled').write_text('yes')
  return {{'method':method,'controller_running':False}}
 def close(self):pass
native.Native=FakeNative
native.check_idle=lambda *a,**k:None
worker.rpc_stream({channel!r})
'''
        s=RPCStream({},channel,argv=[sys.executable,'-u','-c',source],startup_timeout=3)
        self.streams.append(s);return s

    def test_100_requests_reuse_one_native_session_and_survive_idle(self):
        s=self.stream('action')
        for _ in range(100):self.assertEqual(s.request('get_robot_info',timeout=2)['data']['method'],'get_robot_info')
        time.sleep(.7)
        self.assertEqual(s.request('get_status',timeout=2)['data']['method'],'get_status')
        self.assertEqual((self.root/'opens').read_text().splitlines(),['action'])
        self.assertEqual(s.requests_sent,101)

    def test_preflight_withdrawal_keeps_channel_and_sends_nothing(self):
        stream=self.stream('action')
        with self.assertRaises(NotExecuted):
            stream.request('execute_manipulation',{'DualFollowXquatTrajectoryReq':{}},
                           write=True,expected_boot='test-boot',before_dispatch=lambda:False,timeout=2)
        self.assertFalse((self.root/'active').exists())
        self.assertEqual(stream.request('get_status')['data']['method'],'get_status')

    def test_stop_channel_works_during_blocked_action(self):
        pool=ControlChannels.__new__(ControlChannels)
        pool.stop=self.stream('stop');pool.action=self.stream('action')
        result=[];errors=[]
        def run():
            try:result.append(pool.request('execute_manipulation',{'DualFollowXquatTrajectoryReq':{}},write=True,expected_boot='test-boot',timeout=3))
            except Exception as e:errors.append(e)
        t=threading.Thread(target=run);t.start()
        deadline=time.monotonic()+2
        while not (self.root/'active').exists() and time.monotonic()<deadline:time.sleep(.01)
        self.assertTrue((self.root/'active').exists())
        stopped=pool.request('cancel',{},write=True,expected_boot='test-boot',timeout=2)
        t.join(3)
        self.assertFalse(t.is_alive());self.assertFalse(errors)
        self.assertEqual(stopped['data']['method'],'cancel')
        self.assertEqual(result[0]['data']['result']['status'],2)
        self.assertEqual((self.root/'opens').read_text().splitlines(),['stop','action'])

    def test_disconnect_does_not_reconnect_or_replay(self):
        s=self.stream('action',fail=True)
        with self.assertRaises(RuntimeError):s.request('get_robot_info',timeout=2)
        with self.assertRaises(RuntimeError):s.request('get_robot_info',timeout=2)
        self.assertEqual(s.requests_sent,1)
        self.assertEqual((self.root/'opens').read_text().splitlines(),['action'])

    def test_action_cannot_start_without_reserved_stop_channel(self):
        pool=ControlChannels.__new__(ControlChannels)
        pool.stop=self.stream('stop');pool.action=self.stream('action');pool.stop.close()
        with self.assertRaisesRegex(RuntimeError,'Stop channel'):
            pool.request('execute_manipulation',{},write=True,expected_boot='test-boot')
        self.assertEqual(pool.action.requests_sent,0)

    def test_capacity_rejection_is_preserved_and_transport_closed(self):
        w=MagicMock();w.recv.return_value=mp_pack({'type':'rejected','error':'session_capacity'})
        with patch('native.WS',return_value=w),patch('native.Path.read_text',return_value='fake-test-token'):
            with self.assertRaisesRegex(RuntimeError,'session_capacity'):Native()
        w.close.assert_called_once()

    def test_resume_uses_existing_identity_and_new_request_sequence(self):
        from wire import mp_unpack
        w=MagicMock();w.recv.return_value=mp_pack({'type':'hello','client_session_id':'old-session','server_boot_id':'old-boot'})
        with patch('native.WS',return_value=w),patch('native.Path.read_text',return_value='fake-test-token'):
            n=Native('old-session','old-boot')
        hello=mp_unpack(w.send_binary.call_args.args[0])
        self.assertEqual(hello['client_session_id'],'old-session')
        self.assertEqual(hello['server_boot_id'],'old-boot')
        self.assertGreater(n.seq,1_000_000)
        self.assertLess(n.seq,2**64)
        n.close()


if __name__=='__main__':unittest.main()
