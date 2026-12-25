"""Use the official model protocol, historical camera frames and no physical I/O."""
import asyncio
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest
from urllib.parse import quote

import msgpack
import websockets

import bridge as b
from playground_view import Monitor, server
from recording import Recording, sample
from test_bridge import Fixture, StreamingServerCfg, StreamingInferenceServer, fake_rows


def fixture_source():
    info, raw, meta = b.load_sample(b.SAMPLE)
    obs = dict(x1_metadata=meta, **{"camera_"+k: b.base64.b64encode(r).decode()
                                   for k,r in zip(b.KEYS,raw)})
    def get(route):
        return {"observation":obs, "diagnostics":dict(robot_info=info)}[route]
    return lambda: sample(get)


class RecordingTests(unittest.IsolatedAsyncioTestCase):
    def test_missing(self):
        images, data = sample(lambda route: {})
        self.assertIsNone(images)
        self.assertIn("camera_error",data)
        self.assertIn("tcp_error",data)
        self.assertNotIn("tcp",data)

    async def test_ora_relay(self):
        cfg = StreamingServerCfg(checkpoint_sha256="synthetic", config_sha256="fixture",
            camera_keys=tuple(b.CAMERAS),camera_shapes=tuple(map(tuple,b.SHAPES)),
            action_horizon=5, action_dim=20, state_dim=20, replan_stride=5,
            action_start_offset_steps=5, action_space_id=b.SPACE, max_context_tokens=131072, port=0)
        with tempfile.TemporaryDirectory() as folder:
            async with StreamingInferenceServer(Fixture(), cfg).serve() as engine:
                upstream = f"ws://127.0.0.1:{engine.sockets[0].getsockname()[1]}"
                app = Monitor([upstream], [], [], server.MediaTools(None,None))
                app.task = app.voice = None
                app.recorder.current = run = Recording("sample", root=Path(folder), source=fixture_source())
                try:
                    async with websockets.serve(app.relay,"127.0.0.1",0) as proxy:
                        url = f"ws://127.0.0.1:{proxy.sockets[0].getsockname()[1]}/ws?tab=sample&model={quote(upstream)}"
                        info, raw, _ = b.load_sample(b.SAMPLE)
                        anchor = b.Anchor(info, json.loads((b.HERE/"frames.json").read_text()))
                        class RelayEpisode(b.Episode):
                            async def start(self):
                                assert "relay_link" in await self.ws.recv()
                                await super().start()
                        async with RelayEpisode(url, "Offline fixture") as episode:
                            await asyncio.wait_for(episode.step(b.model_images(raw),anchor.state),5)
                            reply = msgpack.packb(dict(type="reply",id="pilot-1",
                                exec_metrics=dict(status="interrupted",reason="target_unreachable",executed_steps=0)))
                            app.recorder.tap("sample","url",reply)
                            app.recorder.tap("other","url",reply)
                            await asyncio.sleep(1.1)
                finally:
                    run.stop()
                    await asyncio.to_thread(run.thread.join, 8)
            self.assertEqual(run.state,"saved",run.error)
            def lines(name):
                return [json.loads(x) for x in (run.folder/name).read_text().splitlines()]
            events, frames = lines("events.jsonl"), lines("frames.jsonl")
            self.assertEqual(len(frames),math.ceil(run.end*5))
            self.assertEqual([f["t"] for f in frames],[i/5 for i in range(len(frames))])
            self.assertTrue(any("captures" in f and "tcp" in f for f in frames))
            self.assertEqual([e["text"] for e in events if e["type"]=="text_delta"],["test"])
            self.assertEqual([e["reason"] for e in events if e["type"]=="receipt"],["target_unreachable"])
            self.assertEqual([e["actions"] for e in events if e["type"]=="action_chunk"], [fake_rows().tolist()])
            self.assertEqual(frames[-1]["last_event"],len(events))
            output = subprocess.check_output(["ffprobe","-v","error","-count_frames","-show_entries",
                "stream=r_frame_rate,nb_read_frames,width,height","-of","json",str(run.folder/"review.mp4")])
            self.assertEqual(json.loads(output)["streams"][0],dict(width=1920,height=1080,
                             r_frame_rate="5/1",nb_read_frames=str(len(frames))))
