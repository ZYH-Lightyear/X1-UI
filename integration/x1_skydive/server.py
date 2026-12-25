"""Loopback web console. Startup and preview use only local files."""
import argparse
import recording
import base64
import json
import mimetypes
import os
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("X1_ROOT",HERE.parents[1]))
BRIDGE=ROOT/"integration/x1_roboapi"
sys.path.insert(0,str(BRIDGE))
sys.path.insert(0,str(BRIDGE.parent/"x1_pear/vendor"))
from direct import Channel, StateFeed, Cameras, credentials
from step import validate

CONFIG=json.loads((HERE/"config.json").read_text())
SAMPLE=HERE/"preview"
STATIC=HERE/"static"
SECRET=secrets.token_urlsafe(32)


def telemetry(info):
    return dict(sequence=str(info["sensor_sequence"]),joints=info["motor_angles_rad"],
        arms=[dict(pose=a["ee_xquat_in_base"],jaw=a["gripper_angle"],
                   grasped=a.get("grasped"),running=a.get("running")) for a in info["arms"]])


def preview():
    sample=json.loads((SAMPLE/"samples.json").read_text())[0]
    result=telemetry(sample["info"])
    result.update(timestamp=sample["host_time"],frames={k:"data:image/jpeg;base64,"+
        base64.b64encode((SAMPLE/(k+".jpg")).read_bytes()).decode() for k in ("ego","left","right")})
    return result


class Robot:
    def __init__(self):
        self.lock=threading.RLock()
        self.control=threading.Lock()
        self.connected=False
        self.state=self.cameras=None
        self.action=self.stop=None
        self.active=None
        self.boot=None
        self.session=None

    def connect(self,owner=None):
        with self.control:
            if self.connected and owner==self.session:
                return dict(session=self.session)
            if self.connected:raise ValueError("Another page is already connected")
            try:
                host,token=credentials(CONFIG)
                self.stop=Channel(host,token,'stop',CONFIG)
                self.action=Channel(host,token,'action',CONFIG)
                self.boot=self.action.boot
                if self.stop.boot!=self.boot:raise RuntimeError("Controller session changed")
                self.state=StateFeed(host,token,CONFIG,self.boot)
                if not self.action.healthy or not self.stop.healthy:
                    raise RuntimeError("Controller session changed")
                self.cameras=Cameras(CONFIG)
                print("KSystem control, stop and telemetry connected independently of cameras",flush=True)
                self.session=secrets.token_urlsafe(20)
                self.first_read=True
                self.connected=True
                return dict(session=self.session)
            except Exception:
                self.close()
                raise

    def close(self):
        with self.lock:
            self.connected=False
            self.session=None
        for worker in (self.cameras,self.state,self.action,self.stop):
            if worker:worker.close()
        self.cameras=self.state=self.action=self.stop=self.boot=None

    def monitor(self):
        # A second local tab can observe an existing connection without owning it.
        with self.lock:
            if not self.connected:raise ValueError("No active X1 connection")
            data=self.read(self.session)
            cameras=self.cameras
        return dict(data,**cameras.read())

    def video(self,session):
        with self.lock:
            self.check(session)
            cameras=self.cameras
        return cameras.read()

    def check(self,session):
        if not self.connected or session!=self.session:raise ValueError("Reconnect to X1")

    def read(self,session):
        with self.lock:
            self.check(session)
            info,status,last=self.state.read()
            age=time.monotonic()-last
            if not self.action.healthy or not self.stop.healthy:
                raise RuntimeError("Controller connection changed")
            if age>CONFIG["state_max_age_s"] or info["sensor_stale"]:
                raise RuntimeError("Waiting for fresh KSystem joint feedback")
            ready=(status["controller_available"] and not info["controller_running"] and
                not status["actions"] and not info.get("body_teach_mode_enabled") and
                all(not (a["disabled"] or a["faulted"] or a["teach_mode_enabled"] or a["running"]) for a in info["arms"]))
            if self.first_read:
                self.first_read=False
                print("KSystem state before video: ready =",ready,"sequence =",info["sensor_sequence"],flush=True)
            return dict(telemetry(info),age=age,
                        ready=ready and not self.active,busy=bool(self.active))

    def cancel(self,session):
        with self.lock:
            self.check(session)
            op=self.active
            if not op:return dict(message="No Skydive action in progress")
            op["cancel"]=True
            accepted=op.get("id")
        if accepted:self.cancel_sent(op)
        return dict(message="Stop requested")

    def cancel_sent(self,op):
        with self.lock:
            if self.active is not op or op.get("sent"):return
            op["sent"]=True
            try:
                self.stop.request("cancel",{"reason":"skydive_step_stop","arm_id":op["arm"]},
                                  write=True,expected_boot=self.boot,timeout=3)
            except Exception:
                op["sent"]=False
                raise

    def step(self,session,step):
        validate(step)
        if not self.control.acquire(False):raise ValueError("X1 is busy")
        try:
            with self.lock:
                if not self.read(session)["ready"]:raise ValueError("Controller unavailable or busy")
                op={"arm":int(step["arm"]=="right"),"cancel":False}
                self.active=op
            def accepted(v):
                with self.lock:
                    op["id"]=v["action_id"]
                    cancelled=op["cancel"]
                if cancelled:self.cancel_sent(op)
            def permitted():
                with self.lock:
                    # Channel.request has just read and checked the live KSystem state.
                    return (self.active is op and not op["cancel"] and self.connected
                            and self.session==session and self.stop.healthy)
            msg=self.action.request("step",step,write=True,expected_boot=self.boot,
                 before_dispatch=permitted,on_accepted=accepted,timeout=90)
            final=msg["data"]
            result=final["result"]
            if final["action_id"]!=op.get("id") or final["server_boot_id"]!=self.boot:
                raise RuntimeError("Unmatched KSystem action receipt")
            problems=[r.get("terminal_reason") or r.get("code") or "Interrupted"
                for r in result.get("resources",[]) if r.get("status") or r.get("stopped_by_force")
                or r.get("current_limit_reached") or r.get("contact_detected") or r.get("target_reached") is False]
            message=" · ".join(problems) or result.get("error") or result.get("terminal_reason") or result["code"]
            return dict(ok=result["status"]==0 and not problems,message=message,id=final["action_id"])
        finally:
            with self.lock:self.active=None
            self.control.release()


robot=Robot()
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass

    def respond(self,code,obj,mime="application/json"):
        raw=obj if isinstance(obj,bytes) else json.dumps(obj,allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type",mime)
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Content-Security-Policy","default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.send_header("Content-Length",str(len(raw)))
        self.end_headers()
        try:self.wfile.write(raw)
        except (BrokenPipeError,ConnectionResetError):pass

    def trusted(self):
        return self.headers.get('Host')==f"127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        if not self.trusted():return self.respond(403,{})
        path=urlparse(self.path).path
        try:
            if path=="/preview":return self.respond(200,dict(preview(),key=SECRET))
            if path=="/monitor":return self.respond(200,robot.monitor())
            if path=="/cameras":return self.respond(200,robot.video(self.headers.get("X-Session")))
            if path=="/state":return self.respond(200,robot.read(self.headers.get("X-Session")))
            name="index.html" if path=="/" else path[1:]
            if "/" in name or not (STATIC/name).is_file():return self.respond(404,{})
            self.respond(200,(STATIC/name).read_bytes(),mimetypes.guess_type(name)[0] or "application/octet-stream")
        except Exception as e:self.respond(409,dict(error=str(e)))

    def do_POST(self):
        if not self.trusted() or self.headers.get("Origin")!="http://"+self.headers["Host"] or self.headers.get("X-Key")!=SECRET:
            return self.respond(403,dict(error="Local page required"))
        try:
            length=int(self.headers["Content-Length"])
            if self.path=="/record/start" and length==0:
                return self.respond(200,recording.create())
            if self.path=="/record/write":
                if not 0<=length<=recording.MAX_CHUNK:raise ValueError("Invalid video chunk size")
                self.connection.settimeout(15)
                data=self.rfile.read(length)
                if len(data)!=length:raise ValueError("Incomplete chunk")
                return self.respond(200,recording.save(self.headers["X-Recording"],
                                    int(self.headers["X-Offset"]),data))
            if not 0<length<=512:raise ValueError("Invalid body")
            obj=json.loads(self.rfile.read(length))
            session=self.headers.get("X-Session")
            if self.path=="/connect":answer=robot.connect(session)
            elif self.path=="/disconnect":
                if not robot.control.acquire(False):raise ValueError("Wait for motion to finish")
                try:
                    robot.check(session)
                    robot.close()
                    answer={}
                finally:robot.control.release()
            elif self.path=="/step":answer=robot.step(session,obj)
            elif self.path=="/stop":answer=robot.cancel(session)
            else:return self.respond(404,{})
            self.respond(200,answer)
        except Exception as e:self.respond(409,dict(error=str(e)[:230]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--port",type=int,default=8787)
    args=p.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as http:
        print(f"X1 Control · HB200s V3 · http://127.0.0.1:{http.server_port}",flush=True)
        try:http.serve_forever()
        except KeyboardInterrupt:pass
        finally:robot.close()
