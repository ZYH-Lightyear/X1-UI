"""SSH workers, kept alive for observations; no passwords or tokens in files."""
import base64
import json
import os
from pathlib import Path
import shlex
import subprocess
import threading
import time
import queue
import zlib

HERE=Path(__file__).resolve().parent
SESSION_FILE=HERE/'runtime/native-sessions.json'
SESSION_LOCK=threading.Lock()


def save_session(config,role,boot,session_id):
    if not session_id:return
    with SESSION_LOCK:
        record=json.loads(SESSION_FILE.read_text()) if SESSION_FILE.exists() else {'machine_id':config['machine_id'],'sessions':{}}
        if record['machine_id']!=config['machine_id']:raise RuntimeError('Session store belongs to another machine')
        value={'server_boot_id':boot,'client_session_id':session_id}
        if record['sessions'].get(role)==value:return
        record['sessions'][role]=value;SESSION_FILE.parent.mkdir(parents=True,exist_ok=True)
        temp=SESSION_FILE.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2));temp.chmod(0o600);temp.replace(SESSION_FILE)


def command(config,mode,pairs=None,hand=False,allow_write=False,channel=None,*,resume_state=True):
    wire=(HERE.parent/'x1_pear/vendor/wire.py').read_text()
    native=(HERE/'native.py').read_text();worker=(HERE/'worker.py').read_text()
    args=['x1-worker',mode]
    if pairs:args+=['--pairs',json.dumps(pairs)]
    if mode=='cameras':args+=['--camera-width',str(config.get('camera_output_width',640)),'--camera-fps',str(config.get('camera_transport_fps',5.5))]
    if allow_write:args+=['--allow-write']
    if channel:args+=['--channel',channel]
    role=channel if mode=='rpc-stream' else ('state' if mode=='state' else None)
    if role and (role!="state" or resume_state) and SESSION_FILE.exists():
        record=json.loads(SESSION_FILE.read_text())
        if record['machine_id']!=config['machine_id']:raise RuntimeError('Session store belongs to another machine')
        session=record['sessions'].get(role)
        if session:args+=['--session-id',session['client_session_id'],'--session-boot',session['server_boot_id']]
    # Install source modules in process memory; no files installed on the robot.
    source='import sys,types\n'
    for name,text in [('wire',wire),('native',native)]:
        source+=f'm=types.ModuleType({name!r});sys.modules[{name!r}]=m;exec({text!r},m.__dict__)\n'
    source+=f'sys.argv={args!r}\n'+worker
    # Leave room for SSH multiplexing headers and the nested handcam command.
    payload=base64.b64encode(zlib.compress(source.encode())).decode()
    code='import base64,zlib;exec(zlib.decompress(base64.b64decode('+repr(payload)+')))'
    remote='python3 -u -c '+shlex.quote(code)
    if hand:remote='ssh -T -o BatchMode=yes -o ConnectTimeout=8 handcam '+shlex.quote(remote)
    argv=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2']
    socket=os.getenv('X1_SSH_SOCKET',config['ssh'].get('socket',''))
    if socket:argv+=['-S',socket]
    argv+=[os.getenv('X1_SSH_HOST',config['ssh']['host']),remote]
    return argv


class Feed:
    def __init__(self,argv,on_data,on_error):
        self.process=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
        self.errors=[];self.stopping=False
        def err():
            for line in self.process.stderr:
                self.errors.append(line.strip());self.errors=self.errors[-8:]
        def read():
            failure=None
            try:
                for line in self.process.stdout:
                    if len(line)>4*1024*1024:raise RuntimeError('Worker frame too large')
                    value=json.loads(line)
                    if value.get('event')=='error':raise RuntimeError(value['error'])
                    on_data(value)
            except Exception as exc:failure=str(exc);on_error(failure)
            finally:
                if not self.stopping and failure is None:on_error('Worker exited: '+'; '.join(self.errors))
        self.threads=[threading.Thread(target=err,daemon=True),threading.Thread(target=read,daemon=True)]
        for t in self.threads:t.start()

    def close(self):
        self.stopping=True
        if self.process.poll() is None:self.process.terminate()
        try:self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:self.process.kill();self.process.wait()


class NotExecuted(RuntimeError):
    """The worker proved no native action was accepted. Keep the channel."""


class RPCStream:
    """Serialized, correlated calls on one SSH/native session; no auto reconnect."""
    def __init__(self,config,channel,*,argv=None,startup_timeout=12):
        self.channel=channel;self.lock=threading.Lock();self.events=queue.Queue()
        self.boot=None;self.error=None;self.closed=False;self.sequence=0;self.requests_sent=0
        self.process=subprocess.Popen(argv or command(config,'rpc-stream',allow_write=True,channel=channel),
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
        self.stderr=[]
        def errors():
            for line in self.process.stderr:self.stderr.append(line.strip());self.stderr=self.stderr[-8:]
        def reader():
            try:
                for line in self.process.stdout:
                    msg=json.loads(line)
                    if msg.get('event')=='heartbeat':
                        if self.boot and msg.get('server_boot_id')!=self.boot:raise RuntimeError('Controller boot changed')
                        continue
                    if msg.get('event')=='error':self.error=msg.get('error','Worker error')
                    self.events.put(msg)
            except Exception as e:self.error=str(e)
            finally:
                if not self.closed:self.error=self.error or 'Persistent '+channel+' channel disconnected'
                self.events.put({'event':'disconnected','error':self.error or 'Channel closed'})
        threading.Thread(target=errors,daemon=True).start()
        threading.Thread(target=reader,daemon=True).start()
        try:
            msg=self.events.get(timeout=startup_timeout)
            if msg.get('event')!='ready':raise RuntimeError(msg.get('error','Persistent channel failed to initialize'))
            self.boot=msg['server_boot_id']
            self.session_id=msg.get('client_session_id')
            if argv is None:save_session(config,channel,self.boot,self.session_id)
        except Exception:
            self.close();raise

    @property
    def healthy(self):return bool(self.boot and not self.error and not self.closed and self.process.poll() is None)

    def request(self,method,params=None,write=False,expected_boot=None,on_accepted=None,timeout=90,before_dispatch=None):
        with self.lock:
            if not self.healthy:raise RuntimeError(self.error or 'Persistent channel unavailable; no reconnect or replay')
            if write and expected_boot!=self.boot:raise RuntimeError('Controller identity changed before dispatch')
            self.sequence+=1;ident=str(self.sequence)
            payload={'id':ident,'method':method,'params':params or {},'write':write,'expected_boot':expected_boot,'timeout':timeout}
            if before_dispatch is not None:
                payload['confirm_dispatch']=True
            accepted=False
            confirmed=False
            try:
                self.process.stdin.write(json.dumps(payload)+'\n');self.process.stdin.flush();self.requests_sent+=1
                deadline=time.monotonic()+timeout+5
                while True:
                    msg=self.events.get(timeout=max(.001,deadline-time.monotonic()))
                    if msg.get('event') in ('error','disconnected'):raise RuntimeError(msg.get('error','Connection failed'))
                    if msg.get('id')!=ident or msg.get('server_boot_id')!=self.boot:
                        raise RuntimeError('Uncorrelated persistent RPC response')
                    if msg.get('event')=='not_executed' and not accepted:
                        raise NotExecuted(msg.get('reason','Not executed'))
                    if msg.get('event')=='preflight_ok':
                        if before_dispatch is None or confirmed or accepted:
                            raise RuntimeError('Unexpected dispatch confirmation')
                        confirmed=True
                        reply={'id':ident,'boot':self.boot,'commit':bool(before_dispatch())}
                        self.process.stdin.write(json.dumps(reply)+'\n')
                        self.process.stdin.flush()
                    if msg.get('event')=='accepted':
                        accepted=True
                        if on_accepted:on_accepted(msg)
                    if msg.get('event')=='result':return msg
            except NotExecuted:
                raise
            except Exception as e:
                self.error=str(e) or 'Persistent RPC timed out; outcome unknown'
                self.close()
                raise RuntimeError(self.error) from e

    def close(self):
        if self.closed:return
        self.closed=True
        try:
            if self.process.poll() is None:
                try:self.process.stdin.write('{"close":true}\n');self.process.stdin.flush()
                except (OSError,ValueError):pass
                try:self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:self.process.terminate()
                try:self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        finally:
            for stream in (self.process.stdin,self.process.stdout,self.process.stderr):
                try:stream.close()
                except (OSError,ValueError):pass


class ControlChannels:
    def __init__(self,config):
        # Reserve Stop before allowing any action channel to exist.
        self.stop=RPCStream(config,'stop')
        try:
            self.action=RPCStream(config,'action')
            if self.action.boot!=self.stop.boot:raise RuntimeError('Control channels have different controller boots')
        except Exception:
            self.stop.close()
            if hasattr(self,'action'):self.action.close()
            raise

    def request(self,method,params=None,*,stop=False,**kwargs):
        channel=self.stop if stop or method=='cancel' else self.action
        if kwargs.get('write') and method!='cancel' and not self.stop.healthy:
            raise RuntimeError('Reserved Stop channel unavailable; no action dispatched')
        return channel.request(method,params,**kwargs)

    def diagnostics(self):
        return {name:{'healthy':c.healthy,'server_boot_id':c.boot,'client_session_id':c.session_id,'requests_sent':c.requests_sent,'error':c.error}
                for name,c in (('action',self.action),('stop',self.stop))}

    def close(self):self.action.close();self.stop.close()


def rpc(config,method,params=None,write=False,expected_boot=None,on_accepted=None,timeout=90):
    argv=command(config,'rpc',allow_write=write)
    p=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    payload={'method':method,'params':params or {},'write':write,'expected_boot':expected_boot,'timeout':timeout}
    errors=[];events=[];result=None
    def drain():
        for line in p.stderr:
            errors.append(line.strip())
            if len(errors)>10:errors.pop(0)
    threading.Thread(target=drain,daemon=True).start()
    # Timeout kills this client only. It never implies that the robot stopped.
    timer=threading.Timer(timeout+12,lambda:p.kill() if p.poll() is None else None);timer.start()
    try:
        p.stdin.write(json.dumps(payload)+'\n');p.stdin.close()
        for line in p.stdout:
            msg=json.loads(line);events.append(msg)
            if msg.get('event')=='accepted' and on_accepted:on_accepted(msg)
            if msg.get('event')=='error':raise RuntimeError(msg['error'])
            if msg.get('event')=='result':result=msg
        if p.wait()!=0 or result is None:raise RuntimeError('SSH RPC failed or result unknown: '+'; '.join(errors))
        return result
    finally:
        timer.cancel()
        if p.poll() is None:p.terminate()
        try:p.wait(timeout=3)
        except subprocess.TimeoutExpired:p.kill();p.wait()
