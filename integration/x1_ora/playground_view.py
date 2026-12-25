"""Serve the official Ora Playground and StationServer with X1 camera previews."""
import asyncio
import argparse
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
import base64
import contextlib
import json
import logging
import urllib.request

import msgpack
import websockets

from bridge import KEYS, HERE, model_images
from ora.playground import server, station_server
from operator_session import X1Station
from feedback import recent
from recording import Recorder


def cameras():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open("http://127.0.0.1:18766/v1/observation", timeout=2) as res:
        obs = json.load(res)
    captures = obs["x1_metadata"]["captures"]
    ids = [str(captures[k]["capture_seq"]) for k in KEYS]
    frames = model_images([base64.b64decode(obs["camera_"+k].split(",")[-1], validate=True) for k in KEYS])
    return {"images": frames, "metrics": {"x1_seq": ids}}


async def station(ws, native):
    # Feed the cameras between actions too, without requesting a policy observation.
    async def stream():
        previous = None
        while True:
            try:
                frame = await asyncio.to_thread(cameras)
            except (OSError, ValueError, KeyError) as error:
                logging.warning("Camera unavailable: %s", error)
                await asyncio.sleep(1)
                continue
            if previous != frame["metrics"]["x1_seq"]:
                await ws.send(msgpack.packb(dict(type="preview", **frame)))
                previous = frame["metrics"]["x1_seq"]
            await asyncio.sleep(.26)

    stream_task = asyncio.create_task(stream())
    try:
        await native.handle(ws)
    finally:
        stream_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, websockets.ConnectionClosed):
            await stream_task


class Monitor(server.AgentUIServer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorder = Recorder()

    async def _relay(self, browser):
        if browser.request.path.partition("?")[0] != "/x1-record":
            return await super()._relay(browser)
        owner = server._client(browser.request)
        if not owner:
            return await browser.close(1008, "Missing tab")
        async for raw in browser:
            await browser.send(json.dumps(self.recorder.command(owner, json.loads(raw))))

    async def _linked(self, browser, key, target, up, down, opened):
        # Observe both sides of the unmodified vendor relay, including piloted chunks.
        owner, channel = key[:2]

        async def outgoing(frame):
            if channel == "model":
                self.recorder.tap(owner, channel, frame)
            return await up(frame)

        async def incoming(frame):
            self.recorder.tap(owner, channel, frame)
            return await down(frame)

        return await super()._linked(browser, key, target, outgoing, incoming, opened)

    async def process_request(self, connection, request):
        if request.headers.get("Upgrade", "").lower() == "websocket":
            if (request.headers.get("Host") != "127.0.0.1:8770" or
                    request.headers.get("Origin") != "http://127.0.0.1:8770"):
                return connection.respond(HTTPStatus.FORBIDDEN, "Local X1 console only")
            return None
        if request.path == "/api/x1-feedback":
            if request.headers.get("Host") != "127.0.0.1:8770":
                return connection.respond(HTTPStatus.FORBIDDEN, "Local X1 console only")
            response = server._json(await asyncio.to_thread(recent))
        else:
            response = await super().process_request(connection, request)
        if response is not None:
            response.headers["X-Frame-Options"] = "SAMEORIGIN"
        return response

    def _static_stamp(self):
        return super()._static_stamp(), tuple((HERE/name).stat().st_mtime_ns
                                              for name in ("monitor.html", "feedback.html", "recording.html"))

    def _index(self, path):
        # Keep the vendor checkout untouched. Use its empty 3D stage for an enlarged camera.
        monitor = (HERE/"monitor.html").read_bytes().replace(b"<!-- feedback -->", (HERE/"feedback.html").read_bytes())
        monitor = monitor.replace(b"<!-- recording -->", (HERE/"recording.html").read_bytes())
        return super()._index(path).replace(b"</body>", monitor+b"</body>")


async def main():
    server.AgentUIServer = Monitor
    args = argparse.Namespace(model_headers=None, whisper_cli=None, whisper_model=None,
        model=["ws://127.0.0.1:18372"], station=[], diagnostics=[],
        view_port=[], task=None, voice=False, host="127.0.0.1", port=8770)
    with ThreadPoolExecutor(1) as physics:
        x1 = X1Station()
        print("X1_FRAMES", json.dumps(x1.frames), flush=True)
        native = station_server.StationServer(x1, 3.5, 1.0, physics)
        async def handle(ws):
            await station(ws, native)
        async with websockets.serve(handle, "127.0.0.1", 0, origins=[None]) as listener:
            args.station = [f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}"]
            await server.main_async(args)


if __name__ == "__main__":
    asyncio.run(main())
