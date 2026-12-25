"""Real HTTP handlers and plan conversion, with only the KSystem transport simulated."""
import json
import asyncio
import threading
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import bridge as b
from operator_session import X1Station, Client
from concurrent.futures import ThreadPoolExecutor
import msgpack
import websockets
from ora.playground import server, station_server
from test_bridge import Fixture, StreamingServerCfg, StreamingInferenceServer
from test_bridge import fake_rows

from task_execution import TaskBackend
from backend import NotReady
from transport import NotExecuted
from server import make_server


class Tests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.device = TaskBackend(b.CONFIG,self.tmp.name,b.CLIENT/'runtime/console/dual-calibration.json')
        info, images, _ = b.load_sample(b.SAMPLE)
        self.d = dict(kind='state',machine_id=b.CONFIG['machine_id'],model_name=b.CONFIG['model_name'],
                      model_digest=b.CONFIG['expected_model_digest'],robot_info=info,server_boot_id='boot',
                      robot_monotonic_ns=int(info['sample_timestamp_ns']),
                      status=dict(actions=[],total_actions=0,controller_available=True))
        self.device.update(self.d)
        for key, image in zip(b.KEYS,images):
            self.device.update(dict(kind='camera',name=key,source_age_s=0.,capture_seq=1,
                                    image=b.base64.b64encode(image).decode()))
        self.d['robot_info']['sensor_sequence'] = 100
        self.d['robot_info']['sensor_stale'] = False
        self.device.controls = SimpleNamespace(action=SimpleNamespace(healthy=True),
            stop=SimpleNamespace(healthy=True), diagnostics=lambda: {})
        self.sent = []
        def native(method, params, **kw):
            self.assertEqual(method,'execute_manipulation')
            self.assertTrue(kw['before_dispatch']())
            self.sent.append(params)
            kw['on_accepted']({'action_id':'123'})
            result=dict(status=0,action_id='123',resources=[dict(resource=s+'_arm',status=0,stage='completed',
                target_reached=True,stopped_by_force=False,contact_detected=False,current_limit_reached=False)
                for s in ('left','right')])
            return dict(data=dict(action_id='123',result=result,server_boot_id=kw['expected_boot']))
        self.device.call_native = native
        http = make_server(self.device, 0, allow_motion=True)
        threading.Thread(target=http.serve_forever, args=(.02,), daemon=True).start()
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        self.station = X1Station(Client(http.server_port))
        self.assertNotEqual(http.server_port,18766)
        self.pool = self.enterContext(ThreadPoolExecutor(1))
        self.native = station_server.StationServer(self.station,3.5,1.,self.pool)

    def sample(self):
        import copy
        self.d = copy.deepcopy(self.d)
        self.d['robot_info']['sensor_sequence'] += 1
        self.device.update(self.d)
        for f,_ in list(self.device.images.values()):
            self.device.update(dict(f,capture_seq=f['capture_seq']+1))

    async def test_stop_revokes_pending(self):
        frame = self.station.capture()
        self.device.begin_stop()
        self.device.stopping=False
        with self.assertRaisesRegex(RuntimeError,'superseded'):
            self.station.execute(fake_rows(), frame['state'], None)
        self.assertFalse(self.sent)

    async def test_speed(self):
        frame=self.station.capture()
        self.station.execute(fake_rows(),frame['state'],None,.5)
        req=self.sent[0]['DualFollowXquatTrajectoryReq']
        self.assertAlmostEqual(req['segment_durations_s'][0], 5/15)
        self.assertAlmostEqual(req['linear_velocity_mps'],.01)

    async def test_native_error(self):
        frame=self.station.capture()
        with patch.object(self.device,'execute',return_value={'status':'interrupted','reason':'native_cancelled'}) as call:
            with self.assertRaisesRegex(RuntimeError,'native_cancelled'):
                self.station.execute(fake_rows(),frame['state'],None)
            call.assert_called_once()

    async def test_unreachable_unknown_execution_is_not_skipped(self):
        frame = self.station.capture()
        with patch.object(self.device, "execute", return_value=dict(
                status="interrupted", reason="target_unreachable", executed_steps=None)):
            with self.assertRaisesRegex(RuntimeError, "target_unreachable"):
                self.station.execute(fake_rows(), frame["state"], None)

    async def test_unreachable_then_new_observation(self):
        native = self.device.call_native
        def reject_second(*args, **kw):
            reply = native(*args, **kw)
            if len(self.sent) == 2:
                reply["data"]["result"].update(status=1, stage="terminal_validation",
                    code="target_unreachable", terminal_reason="failed", execution_ids=[],
                    execution_lineage_truncated=False, resources=[])
            return reply
        self.device.call_native = reject_second
        await self.run_fixture_pilot()
        self.assertEqual(self.receipts[1], dict(status="interrupted", reason="target_unreachable",
                                                executed_steps=0))
        self.assertEqual([r["status"] for r in self.receipts],
                         ["completed", "interrupted", "completed", "completed"])
        self.assertEqual(self.refs, [2, 3, 4, 5])

    async def test_pilot(self):
        await self.run_fixture_pilot()
        self.assertEqual([r["status"] for r in self.receipts], ["completed"] * 4)

    async def test_camera_gap_after_execution(self):
        capture = self.device.ora_observation
        gaps = ["Camera capture estimates too far apart (0.576s)",
                "Stale camera left (1.059s)", "Controller state is stale"]
        def intermittent():
            if len(self.sent) == 1 and gaps:
                raise NotReady(gaps.pop(0))
            return capture()
        with patch.object(self.device, "ora_observation", side_effect=intermittent):
            await self.run_fixture_pilot()
        self.assertFalse(gaps)
        self.assertEqual(self.refs, [2, 3, 4, 5])
        self.assertEqual([r["status"] for r in self.receipts], ["completed"] * 4)

    async def test_stale_camera_on_post_recaptures_in_same_pilot(self):
        prepare = self.device.prepare_actions
        anchors = []
        def delayed(body):
            anchors.append(body["_ora_anchor"])
            if len(anchors) != 2:
                return prepare(body)
            with self.device.lock:
                frame, received = self.device.images["ego"]
                with patch.dict(self.device.images, ego=(frame, received - 1.070)):
                    return prepare(body)
        with patch.object(self.device, "prepare_actions", side_effect=delayed):
            await self.run_fixture_pilot()
        self.assertEqual(len(set(anchors)), 5)
        self.assertEqual(self.refs, [2, 3, 4, 5, 6])
        self.assertEqual(self.receipts[1]["reason"], "observation_unavailable")
        self.assertIn("Stale camera ego", self.receipts[1]["detail"])
        self.assertEqual(self.receipts[1]["executed_steps"], 0)
        self.assertEqual(len(self.sent), 4)

    def test_skew_at_final_permit_requires_confirmed_non_execution(self):
        frame = self.station.capture()
        def withdraw(method, params, **kw):
            image, received = self.device.images["left"]
            with patch.dict(self.device.images, left=(image, received - .576)):
                self.assertFalse(kw["before_dispatch"]())
            raise NotExecuted("Withdrawn before native dispatch")
        with patch.object(self.device, "call_native", side_effect=withdraw):
            receipt = self.station.execute(fake_rows(), frame["state"], None)
        self.assertEqual(receipt["reason"], "observation_unavailable")
        self.assertEqual(receipt["executed_steps"], 0)
        self.assertFalse(self.sent)

    def test_stop_revocation_takes_priority_over_stale_camera(self):
        frame = self.station.capture()
        self.device.begin_stop()
        self.device.stopping = False
        self.device.images.clear()
        with self.assertRaisesRegex(RuntimeError, 'superseded'):
            self.station.execute(fake_rows(), frame['state'], None)
        self.assertFalse(self.sent)

    async def test_pause_during_camera_gap(self):
        capture = self.device.ora_observation
        waiting = asyncio.Event()
        loop = asyncio.get_running_loop()
        def gap():
            if len(self.sent) == 4 and not waiting.is_set():
                loop.call_soon_threadsafe(waiting.set)
                raise NotReady("Stale camera ego (1.01s)")
            return capture()
        async def pause():
            await waiting.wait()
            await self.actor.model_up(server._pack(dict(type="pilot", on=False)))
        with patch.object(self.device, "ora_observation", side_effect=gap):
            await asyncio.wait_for(asyncio.gather(self.run_fixture_pilot(), pause()), 12)
        self.assertEqual(len(self.sent), 4)
        self.assertFalse(self.actor.on)

    def test_other_conflict_is_not_retried(self):
        self.station.capture()
        with patch.object(self.device, "ora_observation", side_effect=NotReady("Controller is not started")) as calls:
            with self.assertRaisesRegex(RuntimeError, "409: Controller is not started"):
                self.station.capture()
        calls.assert_called_once()
        self.assertIsNone(self.station.sample)

    async def run_fixture_pilot(self):
        cfg = StreamingServerCfg(checkpoint_sha256="synthetic", config_sha256="fixture",
            camera_keys=tuple(b.CAMERAS),camera_shapes=tuple(map(tuple,b.SHAPES)),
            action_horizon=5, action_dim=20, state_dim=20, replan_stride=5,
            action_start_offset_steps=5, action_space_id=b.SPACE, max_context_tokens=131072, port=0)
        model=Fixture()
        async with StreamingInferenceServer(model, cfg).serve() as srv:
            await asyncio.wait_for(self.pilot(f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}"),12)
        self.assertEqual(len(self.sent),4)
        self.assertGreaterEqual(len(model.frames),5)

    async def pilot(self,url):
        """Use upstream Pilot for the entire rollout. Only emulate browser input and robot feedback."""
        async def feed():
            while True:
                self.sample()
                await asyncio.sleep(.05)

        self.actor = actor = server.Pilot()
        self.receipts, self.refs = [], []
        feed_task=asyncio.create_task(feed())
        self.addCleanup(feed_task.cancel)
        async with websockets.serve(self.native.handle,'127.0.0.1',0) as listener:
            async with websockets.connect('ws://127.0.0.1:'+str(listener.sockets[0].getsockname()[1]),proxy=None) as station, \
                    websockets.connect(url,proxy=None) as model:
                async def show(raw):
                    m=server._unpack(raw)
                    if m['type']=='pilot_stopped':
                        print("pilot stopped",m.get("reason"))
                actor.open_station(SimpleNamespace(up=station))
                actor.open_model(SimpleNamespace(up=model,send=show))
                hello=server._unpack(await actor.station_down(await station.recv()))
                self.assertFalse(hello['pipeline'])
                self.assertEqual(hello['preset'],'real')
                await station.send(server._pack(dict(type="home",id=1,if_away=True)))
                self.assertNotIn("error",server._unpack(await station.recv()))
                self.assertFalse(self.sent)
                async def replies():
                    async for raw in station:
                        packet=server._unpack(raw)
                        if len(self.sent)==4 and actor.on:
                            await actor.model_up(server._pack(dict(type="pilot",on=False)))
                        sent = await actor.station_down(raw)
                        if "exec_metrics" in packet:
                            self.receipts.append(packet["exec_metrics"])
                            self.refs.append(server._unpack(sent)["frame_ref"])
                        if packet.get("error"):
                            raise RuntimeError(packet['error'])
                        if len(self.sent)==4:
                            return
                async def engine():
                    async for raw in model:
                        msg=server._unpack(raw)
                        if msg['type'] in ('error','task_done'):
                            raise RuntimeError(msg.get('message',msg['type']))
                        await actor.model_down(raw)
                async def send(t,**kw):
                    packet=await actor.model_up(server._pack(dict(protocol_version=6,type=t,session_id="station-test",**kw)))
                    if packet is not None:
                        await model.send(packet)
                h=server._unpack(await actor.model_down(await model.recv()))
                await send('start_episode',robot_id='X1',prompt="Pick up the blue cup.",action_space_id=b.SPACE,
                    **(dict(debug_fields=True) if h.get("debug_fields") else {}),
                    **(dict(camera_shapes=b.SHAPES) if h.get('max_image_tokens') else {}))
                reply=server._unpack(await model.recv())
                self.assertEqual(reply['type'],'episode_started',reply.get("message"))
                await send("set_auto_advance",enabled=True)
                await actor.model_up(server._pack(dict(type="pilot",on=True,speed=1.,capture=85)))
                jobs=[asyncio.create_task(replies()),asyncio.create_task(engine())]
                try:
                    import time
                    await send("observation",observation_seq=0, capture_time_ns=time.time_ns(),
                        deadline_budget_ms=3600000., manual=False,images_ref="live",image_encoding="jpeg",
                        jpeg_quality=85,**(dict(proprioception_enabled=True,proprioception_noise=False) if h.get("proprioception_options") else {}),**b.PRESETS["real"]["decode"])
                    done,_=await asyncio.wait(jobs,return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        task.result()
                    self.assertEqual(len(self.sent),4)
                    self.assertFalse(actor.on)
                    return actor.prof
                finally:
                    for task in jobs:
                        task.cancel()
                    await asyncio.gather(*jobs,return_exceptions=True)
                    feed_task.cancel()
