"""Native KSystem connection; used by the in-memory robot worker and tests."""
import select
import time
from pathlib import Path
from wire import WS,mp_pack,mp_unpack


class DispatchRejected(RuntimeError):
    """An explicit, correlated rejection before any action was accepted."""


class Native:
    def __init__(self,session_id=None,session_boot=None,*,host="127.0.0.1",token=None):
        self.w=WS(host,8990,path='/manipulation/v1',timeout=3,max_message_bytes=2*1024*1024)
        try:
            hello={'v':1,'type':'hello','token':token if token is not None else Path('/userdata/manipulation/token').read_text().strip()}
            if session_id:
                if not session_boot:raise ValueError('Session reuse requires the original controller boot')
                hello.update(client_session_id=session_id,server_boot_id=session_boot)
            self.w.send_binary(mp_pack(hello))
            self.hello=mp_unpack(self.w.recv())
            if self.hello.get('type')!='hello':
                reason=self.hello.get('error',self.hello.get('code','invalid_hello'))
                raise RuntimeError('Controller connection rejected: '+str(reason))
            if session_id and (self.hello.get('client_session_id')!=session_id or self.hello.get('server_boot_id')!=session_boot):
                raise RuntimeError('Resumed session identity mismatch')
        except Exception:
            self.w.close()
            raise
        self.boot=self.hello['server_boot_id']
        # A resumed session retains its request/result cache. Never restart at
        # request 1 or risk interpreting a historical action as a new request.
        self.seq=time.time_ns()

    def request(self,method,params=None,write=False,timeout=10,emit=None):
        self.seq+=1;seq=str(self.seq);accepted=None
        self.w.send_binary(mp_pack({'v':1,'type':'call' if write else 'query','server_boot_id':self.boot,
            'request_seq':seq,'method':method,'params':params or {}}))
        deadline=time.monotonic()+timeout;last_ping=0
        while time.monotonic()<deadline:
            if time.monotonic()-last_ping>.5:
                self.w.send_binary(mp_pack({'v':1,'type':'ping','server_boot_id':self.boot}));last_ping=time.monotonic()
            # Finite motions may produce no frames between accepted and result.
            # Wait without entering the per-frame socket timeout, and keep the
            # session heartbeat alive. Never resend the original request.
            if not self.w._buffer:
                remaining=deadline-time.monotonic()
                if remaining<=0:break
                readable,_,_=select.select([self.w.sock],[],[],min(.1,remaining))
                if not readable:continue
            # A socket timeout is an unknown outcome, never a reason to resend.
            r=mp_unpack(self.w.recv(),max_bytes=2*1024*1024)
            if r.get('server_boot_id')!=self.boot:raise RuntimeError('Controller boot changed; no replay')
            if r.get('request_seq')!=seq:continue
            if write and method=='execute_manipulation' and r.get('type')=='rejected' and accepted is None:
                raise DispatchRejected(str(r.get('error','Rejected')))
            if r.get('error') or r.get('type')=='rejected':raise RuntimeError(str(r.get('error','Rejected')))
            if r['type']=='accepted':
                accepted=r['action_id']
                if emit:emit({'event':'accepted','action_id':accepted,'server_boot_id':self.boot})
            elif not write and r['type']=='response':return r['result']
            elif write and r['type']=='result':
                if accepted is None or r['action_id']!=accepted:raise RuntimeError('Uncorrelated action result')
                return {'action_id':accepted,'result':r['result'],'server_boot_id':self.boot}
        raise TimeoutError('Controller result unknown; no replay')

    def close(self):self.w.close()


def check_idle(status,info,require_enabled=True):
    if not status.get('controller_available') or status.get('actions')!=[] or status.get('total_actions',0)!=0 or status.get('actions_truncated'):
        raise RuntimeError('Controller unavailable or busy')
    if status.get('hold_requested') or status.get('cancel_requested'):raise RuntimeError('Hold/cancel active')
    if info.get('sensor_stale') is not False or info.get('controller_running') is not False:raise RuntimeError('Stale state or moving controller')
    if info.get('body_teach_mode_enabled'):raise RuntimeError('Body teach mode active')
    # Stability labels (including warning) are telemetry, not an extra adapter
    # admission threshold. Native KSystem planning/execution owns stability
    # validation using its configured margins and the requested whole-body path.
    valid=info.get('motor_angles_valid',[])
    if len(valid)!=21 or not all(valid):raise RuntimeError('Motor feedback invalid')
    if len(info.get('arms',[]))!=2:raise RuntimeError('Missing arm feedback')
    for a in info['arms']:
        fields=('faulted','running','servo_active','teach_mode_enabled')+(('disabled',) if require_enabled else ())
        if any(a.get(k,True) for k in fields):
            raise RuntimeError('Arm disabled, faulted or busy')
