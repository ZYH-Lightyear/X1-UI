"""X1 backend: live observations, bounded atomic trajectories and truthful results."""
import hashlib
import json
from pathlib import Path
import threading
import time
from geometry import FrameMap,GripperMap,plan_block
from transport import Feed,command,rpc,save_session


class NotReady(RuntimeError):pass

class ObservationUnavailable(NotReady):
    """A new camera or telemetry sample can resolve this read failure."""


class Backend:
    def __init__(self,config,log_dir):
        self.config=config;self.log_dir=Path(log_dir);self.log_dir.mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock();self.feeds=[];self.state=None;self.images={};self.errors={};self.last_seq=None
        self.seq_changed_at=0.;self.active=None;self.epoch=0;self.stopping=False
        self.unknown=(self.log_dir/'unknown-motion.json').exists()
        self.controls=None
        self._state_binding=None
        self._feeds_closed=threading.Event()
        self.frame_maps={s:FrameMap(config['arms'][s]) for s in ('left','right')}
        self.grippers={s:GripperMap(config['grippers'][s]) for s in ('left','right')}
        binding={k:config[k] for k in ('machine_id','model_urdf_sha256','expected_model_digest','arms','grippers','camera_pairs')}
        self.calibration_id=config['machine_id']+'-'+hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()[:16]

    def start_feeds(self):
        for name,mode,pairs,hand in [('state','state',None,False),
            ('head','cameras',self.config['camera_pairs']['head'],False),
            ('hands','cameras',self.config['camera_pairs']['hands'],True)]:
            def error(message,name=name):
                with self.lock:self.errors[name]=message
            self.feeds.append(Feed(command(self.config,mode,pairs,hand),self.update,error))

        # Restart only the read-only telemetry process, never a command or a motion session.
        threading.Thread(target=self._watch_state,daemon=True).start()

    def _watch_state(self):
        failures=0
        while not self._feeds_closed.wait(1):
            feed=self.feeds[0]  # start_feeds opens the state stream first.
            if feed.process.poll() is None and feed.threads[1].is_alive():
                if time.monotonic()-self.seq_changed_at<1:failures=0
                continue
            feed.close()
            for thread in feed.threads:thread.join(timeout=1)
            if self._feeds_closed.wait(min(30,2**min(failures,5))):return
            failures+=1
            def error(message):
                with self.lock:self.errors['state']=message
            try:
                with self.lock:
                    if self._feeds_closed.is_set():return
                    # Reuse the original state session when possible. An expired
                    # binding must not prevent a new read-only subscription.
                    resume=failures==1 and 'session_expired' not in self.errors.get('state','')
                    argv=command(self.config,'state',resume_state=resume)
                    self.feeds[0]=Feed(argv,self.update,error)
            except (OSError,ValueError,RuntimeError) as exc:
                error(str(exc))

    def update(self,data):
        now=time.monotonic()
        with self.lock:
            if data.get('kind')=='state':
                if data['machine_id']!=self.config['machine_id'] or data['model_name']!=self.config['model_name']:
                    self.state=None;self.errors['state']='Unexpected physical machine or model';return
                expected=self.config.get('expected_model_digest')
                if expected and data.get('model_digest')!=expected:
                    self.state=None;self.errors['state']='Controller model digest changed; recheck geometry';return
                if self.state and data['server_boot_id']!=self.state[0]['server_boot_id'] and self.active:
                    self.latch_unknown('Controller restarted during an action')
                seq=data['robot_info']['sensor_sequence']
                if seq!=self.last_seq:self.last_seq=seq;self.seq_changed_at=now
                self.state=(data,now);self.errors.pop('state',None)
                binding = data['server_boot_id'], data.get('client_session_id')
                if binding[1] and binding != self._state_binding:
                    save_session(self.config, 'state', *binding)
                    self._state_binding = binding
            elif data.get('kind')=='camera':
                self.images[data['name']]=(data,now)
                self.errors.pop('head' if data['name']=='ego' else 'hands',None)

    def current(self):
        with self.lock:
            if self.state is None:raise NotReady('No live state: '+str(self.errors))
            data,received=self.state;now=time.monotonic()
            if now-received>self.config['state_max_age_s'] or now-self.seq_changed_at>self.config['state_max_age_s']:
                raise ObservationUnavailable('Controller state is stale')
            info=data['robot_info']
            source_age=(data['robot_monotonic_ns']-int(info['sample_timestamp_ns']))/1e9
            if not 0<=source_age<self.config['state_max_age_s'] or info.get('sensor_stale',True):
                raise NotReady('Controller sample is stale or clock association changed')
            return data

    def is_started(self,data):
        info=data['robot_info'];valid=info.get('motor_angles_valid',[])
        return data['status'].get('controller_available',False) and len(valid)==21 and all(valid) and len(info.get('arms',[]))==2 and all(
            not a.get('disabled',True) and not a.get('faulted',True) for a in info['arms'])

    def info(self):
        try:
            d=self.current();started=self.is_started(d);error=None;boot=d['server_boot_id']
        except NotReady as e:started=False;error=str(e);boot=None
        with self.lock:
            return {'calibration_id':self.calibration_id,'control_state':'started' if started else 'stopped',
                'machine_id':self.config['machine_id'],'server_boot_id':boot,'backend':'ksystem',
                'motion_enabled':False,'geometry_verified':self.config['geometry_verified'],
                'gripper_mapping_verified':self.config['gripper_mapping_verified'],
                'camera_mapping_verified':self.config['camera_mapping_verified'],
                'error':error,'source_errors':dict(self.errors),'unknown_motion_outcome':self.unknown}

    def camera_frames(self):
        with self.lock:
            now=time.monotonic();images={};capture={};receives=[]
            for name in ('ego','left','right'):
                if name not in self.images:raise ObservationUnavailable('Waiting for camera '+name)
                frame,received=self.images[name]
                if now-received+frame['source_age_s']>self.config['camera_max_age_s']:
                    raise ObservationUnavailable(f'Stale camera {name} ({now-received+frame["source_age_s"]:.3f}s)')
                images['camera_'+name]=frame['image'];receives.append(received-frame['source_age_s'])
                capture[name]={k:v for k,v in frame.items() if k not in ('image','kind')}
            if max(receives)-min(receives)>self.config['max_observation_skew_s']:
                raise ObservationUnavailable(f'Camera capture estimates too far apart ({max(receives)-min(receives):.3f}s)')
            return images,capture

    def observe(self):
        with self.lock:
            d=self.current()
            if not self.is_started(d):raise NotReady('Controller is not started; no automatic Home or enable')
            images,capture=self.camera_frames()
            state=[]
            for i,side in enumerate(('left','right')):
                arm=d['robot_info']['arms'][i]
                state+=self.frame_maps[side].observe(arm['ee_xquat_in_base'])
                state.append(self.grippers[side].observe(arm['gripper_angle']))
            return {'state_eepose':state,**images,'x1_metadata':{'captures':capture,
                'sensor_sequence':d['robot_info']['sensor_sequence'],'server_boot_id':d['server_boot_id'],
                'hardware_synchronized':False,'geometry_verified':self.config['geometry_verified'],
                'gripper_mapping_verified':self.config['gripper_mapping_verified']}}

    def diagnostics(self):
        # Existing state subscription only: troubleshooting does not allocate
        # another controller session or compete with the Stop channel.
        d=self.current()
        return {'server_boot_id':d['server_boot_id'],'status':d['status'],
                'robot_info':d['robot_info'],'adapter':self.info()}

    def ready_to_move(self):
        if self.unknown:raise NotReady('Previous motion outcome is unknown; inspect robot and resolve runtime/unknown-motion.json')
        if not self.config['geometry_verified'] or not self.config['gripper_mapping_verified']:
            raise NotReady('Physical frame/gripper mapping still needs verification')
        if not self.config['camera_mapping_verified']:raise NotReady('Camera identity mapping still needs verification')
        if self.config.get('workspace_base_m') is None:raise NotReady('Workspace not configured')
        data=self.current();info=data['robot_info'];status=data['status']
        if not self.is_started(data) or status.get('actions') or status.get('actions_truncated') or status.get('hold_requested') or status.get('cancel_requested'):
            raise NotReady('Controller unavailable or busy')
        if info.get('controller_running') or info.get('stability_status')!='stable':raise NotReady('Controller moving or unstable')
        if any(a.get('servo_active') or a.get('teach_mode_enabled') for a in info['arms']):raise NotReady('Other control mode active')
        self.observe() # Images must be fresh when a block is admitted.
        return data

    def prepare_actions(self,body):
        data=self.ready_to_move();plan=plan_block(body,self.config,data['robot_info'])
        return {'method':'execute_manipulation','params':plan,'boot':data['server_boot_id'],'rows':len(body['left_arm']),'epoch':self.epoch}

    def prepare_lifecycle(self,op):
        data=self.current()
        configured=self.config['lifecycle'].get(op)
        if not configured:raise NotReady(f'{op} lifecycle is not commissioned; no guessed enable/fold/disable sequence')
        if op=='home':self.ready_to_move()
        if op=='start':
            if self.unknown:raise NotReady('Unknown previous motion outcome')
            if data['status'].get('actions') or data['status'].get('hold_requested') or data['status'].get('cancel_requested'):
                raise NotReady('Controller busy or held')
        return {'lifecycle':op,'commands':configured,'boot':data['server_boot_id'],'rows':None,'epoch':self.epoch}

    def log(self,record):
        with (self.log_dir/'execution.jsonl').open('a') as f:f.write(json.dumps({'time_unix':time.time(),**record},allow_nan=False)+'\n')

    def latch_unknown(self,reason):
        with self.lock:
            self.unknown=True
            (self.log_dir/'unknown-motion.json').write_text(json.dumps({'time_unix':time.time(),'reason':reason})+'\n')

    def cancel_owned(self,reason):
        with self.lock:
            active=self.active
            if active is None:return
            active['stop_requested'].set()
        # Cancel is resource scoped, not action scoped. Exclusive robot control
        # is required; this only runs while our own command is in flight.
        self.call_native('cancel',{'reason':reason,'arm_id':None},write=True,
            expected_boot=active['boot'],timeout=8)

    def call_native(self,method,params=None,*,stop=False,**kwargs):
        if self.controls is not None:return self.controls.request(method,params,stop=stop,**kwargs)
        return rpc(self.config,method,params,**kwargs)

    def stop(self):
        prepared=self.prepare_lifecycle('stop')
        with self.lock:
            self.stopping=True;self.epoch+=1;prepared['epoch']=self.epoch;active=self.active
        try:
            if active:
                self.cancel_owned('x1_roboapi_operator_stop')
                if not active['done'].wait(30):
                    raise NotReady('Cancel did not settle; fold/release not attempted')
            # No release until the configured fold commands have all completed.
            return self.execute(prepared,stopping=True)
        except Exception as e:
            self.latch_unknown(str(e));raise
        finally:
            with self.lock:self.stopping=False

    def execute(self,prepared,stopping=False):
        active={'boot':prepared['boot'],'accepted':None,'done':threading.Event(),'stop_requested':threading.Event()}
        with self.lock:
            if prepared['epoch']!=self.epoch or (self.stopping and not stopping):
                return {'status':'interrupted','executed_steps':0,'error':'Superseded by Stop before native dispatch'}
            if self.active is not None:raise NotReady('Another native action is active')
            self.active=active
        def accepted(event):
            with self.lock:active['accepted']=event['action_id']
            self.log(event)
        try:
            commands=prepared.get('commands',[{'method':prepared.get('method'),'params':prepared.get('params')}])
            for c in commands:
                if active['stop_requested'].is_set():raise RuntimeError('Stop requested before next command')
                active['accepted']=None
                result=self.call_native(c['method'],c['params'],write=True,expected_boot=prepared['boot'],on_accepted=accepted,timeout=90)
                final=result['data'];self.log({'result':final})
                if final['result'].get('status')!=0:
                    raise RuntimeError('Controller action did not complete: '+json.dumps(final['result']))
                self.validate_native_result(final['result'])
            if prepared.get('lifecycle')=='stop':
                # The stop recipe must release both arms, not merely acknowledge cancel.
                result=self.call_native('get_robot_info',stop=True)['data']
                if len(result.get('arms',[]))!=2 or not all(a.get('disabled',False) for a in result['arms']):
                    raise RuntimeError('Controller release was not confirmed')
                return {'status':'stopped'}
            out={'status':'completed'}
            if prepared['rows'] is not None:out['executed_steps']=prepared['rows']
            return out
        except Exception as exc:
            # An atomic KSystem trajectory does not expose consumed waypoint index.
            # Never invent a partial executed_steps count or report completed.
            # Lost admission also has an unknown outcome: absence of an accepted
            # message is not proof that the robot never received the request.
            self.latch_unknown(str(exc))
            accepted_id=active.get('accepted')
            if accepted_id is not None and not active['stop_requested'].is_set():
                try:self.cancel_owned('x1_roboapi_unknown_result')
                except Exception as cancel_error:self.log({'cancel_error':str(cancel_error)})
            self.log({'error':str(exc),'executed_steps':None})
            return {'status':'interrupted','error':str(exc)+'; partial row count unknown, no replay'}
        finally:
            with self.lock:self.active=None;active['done'].set()

    def close(self):
        with self.lock:self._feeds_closed.set()
        if self.controls:self.controls.close()
        for feed in self.feeds:feed.close()

    def validate_native_result(self,result):
        """Subclasses can check resource results beyond the aggregate status."""
