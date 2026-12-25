"""Offline socket-pair regression for delayed motion results; no robot access."""
import socket
import struct
import sys
import threading
import time
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(HERE),str(HERE.parent/'x1_pear/vendor')]
from native import Native
from wire import WS,mp_pack,mp_unpack


class DelayedResultTests(unittest.TestCase):
    def test_idle_wait_heartbeats_without_replaying_action(self):
        client,server=socket.socketpair();client.settimeout(.15);server.settimeout(2)
        n=Native.__new__(Native);n.boot='offline-test';n.seq=0
        n.w=WS.__new__(WS);n.w.sock=client;n.w._buffer=b'';n.w._closed=False;n.w.max_message_bytes=2*1024*1024
        received=[];errors=[]
        def take(count):
            data=b''
            while len(data)<count:
                part=server.recv(count-len(data))
                if not part:raise EOFError()
                data+=part
            return data
        def read():
            a,b=take(2);size=b&127
            if size==126:size=struct.unpack('>H',take(2))[0]
            elif size==127:size=struct.unpack('>Q',take(8))[0]
            mask=take(4);payload=take(size)
            return mp_unpack(bytes(x^mask[i%4] for i,x in enumerate(payload)))
        def send(value):
            data=mp_pack(value)
            header=bytes([0x82,len(data)]) if len(data)<126 else b'\x82\x7e'+struct.pack('>H',len(data))
            server.sendall(header+data)
        def serve():
            try:
                request=read();received.append(request)
                base={'server_boot_id':n.boot,'request_seq':request['request_seq'],'action_id':'1'}
                send(dict(base,type='accepted'))
                start=time.monotonic()
                while time.monotonic()-start<.6:received.append(read())
                send(dict(base,type='result',result={'status':0}))
            except Exception as e:errors.append(e)
        thread=threading.Thread(target=serve);thread.start()
        try:
            result=n.request('execute_manipulation',{'test':True},write=True,timeout=2)
            self.assertEqual(result['result']['status'],0)
            self.assertEqual(sum(x['type']=='call' for x in received),1)
            self.assertGreaterEqual(sum(x['type']=='ping' for x in received),2)
        finally:
            thread.join(3);client.close();server.close()
        self.assertEqual(errors,[])


if __name__=='__main__':unittest.main()
