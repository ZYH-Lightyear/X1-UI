"""Independent KSystem WebSockets for Skydive. No camera traffic on these sockets."""
import subprocess
import threading
import time
import transport
from native import Native, check_idle, DispatchRejected
from step import make_request


def credentials(config):
    # Same trusted SSH target as the camera workers. Token never enters argv or the browser.
    argv=transport.command(config,"state",resume_state=False)
    host=argv[-2].rsplit("@",1)[-1]
    argv[-1]="cat /fcali/manipulation/auth/token"
    proc=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=15)
    token=proc.stdout.strip()
    if proc.returncode or not 32<=len(token)<=256:
        raise RuntimeError("Cannot read Manipulation credentials over SSH")
    return host,token.decode()


class Channel:
    def __init__(self,host,token,role,config):
        self.role=role
        self.lock=threading.Lock()
        self.closed=threading.Event()
        self.client=Native(host=host,token=token)
        self.boot=self.client.boot
        try:
            if self.client.hello['info']['machine_id']!=config['machine_id']:
                raise RuntimeError("Unexpected X1")
            if role=='action':
                profile=self.client.request('get_teleop_profile')
                if profile['model_name']!=config['model_name'] or profile['model_digest']!=config['expected_model_digest']:
                    raise RuntimeError("Unexpected X1 model")
            self.client.request('get_status')
        except Exception:
            self.close()
            raise
        threading.Thread(target=self.heartbeat,daemon=True).start()

    @property
    def healthy(self):
        return not self.closed.is_set()

    def heartbeat(self):
        while not self.closed.wait(.5):
            if not self.lock.acquire(False):continue
            try:
                if self.healthy:self.client.request('get_status',timeout=5)
            except Exception:
                self.close()
            finally:self.lock.release()

    def close(self):
        self.closed.set()
        self.client.close()

    def request(self,method,params,*,write,expected_boot,timeout,before_dispatch=None,on_accepted=None):
        if not write or expected_boot!=self.boot or (self.role,method) not in (('stop','cancel'),('action','step')):
            raise ValueError("Invalid KSystem request")
        with self.lock:
            if not self.healthy:raise RuntimeError("Controller connection changed")
            try:
                if method=='step':
                    status=self.client.request('get_status')
                    info=self.client.request('get_robot_info')
                    try:
                        check_idle(status,info)
                        params=make_request(params,info)
                    except (RuntimeError,ValueError) as exc:
                        raise transport.NotExecuted(str(exc)) from exc
                    # Stop can withdraw this step while the two read-only queries run.
                    if not before_dispatch():
                        raise transport.NotExecuted("Step withdrawn before dispatch")
                    method='execute_manipulation'
                result=self.client.request(method,params,write=True,timeout=timeout,emit=on_accepted)
                return {'data':result}
            except (transport.NotExecuted,DispatchRejected):
                raise
            except Exception:
                self.close()
                raise


class StateFeed:
    """Dedicated read-only KSystem connection. Never fetches images or sends commands."""
    def __init__(self,host,token,config,boot):
        self.lock=threading.Lock()
        self.closed=threading.Event()
        self.data=None
        self.client=Native(host=host,token=token)
        try:
            if self.client.boot!=boot or self.client.hello['info']['machine_id']!=config['machine_id']:
                raise RuntimeError("Controller session changed")
            self.refresh()
        except Exception:
            self.close()
            raise
        threading.Thread(target=self.loop,daemon=True).start()

    def refresh(self):
        now=time.monotonic()
        if self.data is None or now-self.checked>=.45:
            self.status=self.client.request('get_status',timeout=5)
            self.checked=now
        sent=time.monotonic()
        info=self.client.request('get_robot_info',timeout=5)
        with self.lock:
            if self.data is None or info['sensor_sequence']!=self.data[0]['sensor_sequence']:
                self.last=sent
            self.data=(info,self.status,self.last)

    def loop(self):
        try:
            while not self.closed.wait(.12):self.refresh()
        except Exception as exc:
            if not self.closed.is_set():print("KSystem telemetry lost:",type(exc).__name__,flush=True)
            self.close()

    def read(self):
        with self.lock:
            if self.closed.is_set():raise RuntimeError("Controller connection changed")
            return self.data

    def close(self):
        self.closed.set()
        self.client.close()


class Cameras:
    """Read-only camera_gst subscriptions on the X1 head and hand boards."""
    def __init__(self,config):
        self.closed=threading.Event()
        self.lock=threading.Lock()
        self.images={}
        self.config=dict(config, camera_output_width=448, camera_transport_fps=1.5)
        self.started=False

    def read(self):
        with self.lock:
            if not self.started and not self.closed.is_set():
                self.started=True
                for board in ('head','hands'):
                    threading.Thread(target=self.stream,args=(board,),daemon=True).start()
            now=time.monotonic()
            return dict(frames={k:v[0] for k,v in self.images.items()},
                        ages={k:now-v[1] for k,v in self.images.items()})

    def update(self,v):
        with self.lock:
            self.images[v['name']]=(v['image'],time.monotonic()-v['source_age_s'])

    def stream(self,board):
        pairs=self.config['camera_pairs'][board]
        while not self.closed.is_set():
            ended=threading.Event()
            try:
                argv=transport.command(self.config,'cameras',pairs,hand=board=='hands')
                feed=transport.Feed(argv,self.update,lambda reason,event=ended:event.set())
                try:
                    while not self.closed.wait(.5) and not ended.is_set():
                        pass
                finally:
                    feed.close()
            except (OSError,ValueError) as exc:
                print('Camera subscription failed:',board,type(exc).__name__,flush=True)
            if self.closed.wait(2):return
            print('Restarting X1 camera subscription:',board,flush=True)

    def close(self):
        self.closed.set()
