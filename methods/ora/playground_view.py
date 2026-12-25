"""Serve the official Ora Playground and StationServer with X1 camera previews."""

from __future__ import annotations

import argparse
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import contextlib
from http import HTTPStatus
import json
import logging
from pathlib import Path
from typing import Any
import urllib.request

import msgpack
import websockets

from methods.ora._upstream import ensure_ora_importable
from methods.ora.bridge import DEFAULT_ROBOT_PROFILE_ID, KEYS, model_images
from methods.ora.feedback import recent
from methods.ora.operator_session import Client, X1Station
from methods.ora.recording import Recorder
from x1_core.services import load_services_config

ensure_ora_importable()
from ora.playground import server, station_server  # noqa: E402


HERE = Path(__file__).resolve().parent


def cameras(robot_client_url: str | None = None) -> dict[str, Any]:
    base_url = (robot_client_url or load_services_config().roboapi_client_url).rstrip("/")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"{base_url}/v1/observation", timeout=2.0) as res:
        obs = json.load(res)
    captures = obs["x1_metadata"]["captures"]
    ids = [str(captures[k]["capture_seq"]) for k in KEYS]
    frames = model_images(
        [base64.b64decode(obs["camera_" + k].split(",")[-1], validate=True) for k in KEYS]
    )
    return {"images": frames, "metrics": {"x1_seq": ids}}


async def station(ws: Any, native: Any, *, robot_client_url: str | None = None) -> None:
    async def stream() -> None:
        previous = None
        while True:
            try:
                frame = await asyncio.to_thread(cameras, robot_client_url)
            except (OSError, ValueError, KeyError) as error:
                logging.warning("Camera unavailable: %s", error)
                await asyncio.sleep(1.0)
                continue
            if previous != frame["metrics"]["x1_seq"]:
                await ws.send(msgpack.packb({"type": "preview", **frame}))
                previous = frame["metrics"]["x1_seq"]
            await asyncio.sleep(0.26)

    stream_task = asyncio.create_task(stream())
    try:
        await native.handle(ws)
    finally:
        stream_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, websockets.ConnectionClosed):
            await stream_task


class Monitor(server.AgentUIServer):  # type: ignore[misc]
    def __init__(self, *args: Any, playground_port: int = 8770, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.recorder = Recorder()
        self.playground_port = playground_port

    async def _relay(self, browser: Any) -> Any:
        if browser.request.path.partition("?")[0] != "/x1-record":
            return await super()._relay(browser)
        owner = server._client(browser.request)
        if not owner:
            return await browser.close(1008, "Missing tab")
        async for raw in browser:
            await browser.send(json.dumps(self.recorder.command(owner, json.loads(raw))))

    async def _linked(
        self,
        browser: Any,
        key: Any,
        target: Any,
        up: Any,
        down: Any,
        opened: Any,
    ) -> Any:
        owner, channel = key[:2]

        async def outgoing(frame: Any) -> Any:
            if channel == "model":
                self.recorder.tap(owner, channel, frame)
            return await up(frame)

        async def incoming(frame: Any) -> Any:
            self.recorder.tap(owner, channel, frame)
            return await down(frame)

        return await super()._linked(browser, key, target, outgoing, incoming, opened)

    async def process_request(self, connection: Any, request: Any) -> Any:
        expected_host = f"127.0.0.1:{self.playground_port}"
        expected_origin = f"http://{expected_host}"
        if request.headers.get("Upgrade", "").lower() == "websocket":
            if (
                request.headers.get("Host") != expected_host
                or request.headers.get("Origin") != expected_origin
            ):
                return connection.respond(HTTPStatus.FORBIDDEN, "Local X1 console only")
            return None
        if request.path == "/api/x1-feedback":
            if request.headers.get("Host") != expected_host:
                return connection.respond(HTTPStatus.FORBIDDEN, "Local X1 console only")
            response = server._json(await asyncio.to_thread(recent))
        else:
            response = await super().process_request(connection, request)
        if response is not None:
            response.headers["X-Frame-Options"] = "SAMEORIGIN"
        return response

    def _static_stamp(self) -> Any:
        return super()._static_stamp(), tuple(
            (HERE / name).stat().st_mtime_ns
            for name in ("monitor.html", "feedback.html", "recording.html")
        )

    def _index(self, path: Any) -> bytes:
        monitor = (HERE / "monitor.html").read_bytes().replace(
            b"<!-- feedback -->", (HERE / "feedback.html").read_bytes()
        )
        monitor = monitor.replace(b"<!-- recording -->", (HERE / "recording.html").read_bytes())
        return super()._index(path).replace(b"</body>", monitor + b"</body>")


async def main(argv: list[str] | None = None) -> None:
    services = load_services_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default=DEFAULT_ROBOT_PROFILE_ID)
    parser.add_argument("--port", type=int, default=services.ora_playground_port)
    parser.add_argument("--model", default=services.ora_sglang_ws_url)
    parser.add_argument("--robot-client", default=services.roboapi_client_url)
    parser.add_argument("--frames", type=Path, default=None)
    opts = parser.parse_args(argv)

    def make_monitor(*args: Any, **kwargs: Any) -> Monitor:
        return Monitor(*args, playground_port=opts.port, **kwargs)

    server.AgentUIServer = make_monitor
    ui_args = argparse.Namespace(
        model_headers=None,
        whisper_cli=None,
        whisper_model=None,
        model=[opts.model],
        station=[],
        diagnostics=[],
        view_port=[],
        task=None,
        voice=False,
        host=services.local_host,
        port=opts.port,
    )
    with ThreadPoolExecutor(1) as physics:
        x1 = X1Station(
            Client(opts.robot_client),
            frames_path=opts.frames,
            profile=opts.robot,
        )
        print("X1_FRAMES", json.dumps(x1.frames), flush=True)
        native = station_server.StationServer(x1, 3.5, 1.0, physics)

        async def handle(ws: Any) -> None:
            await station(ws, native, robot_client_url=opts.robot_client)

        async with websockets.serve(handle, services.local_host, 0, origins=[None]) as listener:
            ui_args.station = [
                f"ws://{services.local_host}:{listener.sockets[0].getsockname()[1]}"
            ]
            await server.main_async(ui_args)


if __name__ == "__main__":
    asyncio.run(main())
