"""Small bounded MessagePack/WebSocket transport, using only the standard library.

Adapted from the robot's deployed robot/folded/ksys_wire.py (read 2026-11-11)
and preserved from x1_pear/vendor/wire.py (Apache-2.0 / PEAR license notice
retained). The original wire format is retained; framing, handshake and size
checks are strict. Importing this module does not connect to a robot.
"""

from __future__ import annotations

import base64
import hashlib
import math
import os
import socket
import struct
import time
from typing import Any

MAX_MESSAGE_BYTES = 4 * 1024 * 1024
MAX_DEPTH = 32
_FIXED = {
    0xCC: ">B",
    0xCD: ">H",
    0xCE: ">I",
    0xCF: ">Q",
    0xD0: ">b",
    0xD1: ">h",
    0xD2: ">i",
    0xD3: ">q",
    0xCA: ">f",
    0xCB: ">d",
}


def mp_pack(value: Any, max_bytes: int = MAX_MESSAGE_BYTES) -> bytes:
    """Encode the protocol's scalar, array, map and binary MessagePack values."""
    out = bytearray()

    def length(
        prefix: tuple[int | None, int, int],
        count: int,
        fixed: tuple[int, int] | None = None,
    ) -> None:
        if fixed is not None and count < fixed[1]:
            out.append(fixed[0] | count)
        elif prefix[0] is not None and count <= 0xFF:
            out.extend(bytes([prefix[0]]) + struct.pack(">B", count))
        elif count <= 0xFFFF:
            out.extend(bytes([prefix[1]]) + struct.pack(">H", count))
        else:
            out.extend(bytes([prefix[2]]) + struct.pack(">I", count))

    def pack(item: Any, depth: int = 0) -> None:
        if depth > MAX_DEPTH:
            raise ValueError("MessagePack nesting exceeds limit")
        if item is None:
            out.append(0xC0)
        elif item is True:
            out.append(0xC3)
        elif item is False:
            out.append(0xC2)
        elif isinstance(item, int):
            if 0 <= item < 0x80:
                out.append(item)
            elif -32 <= item < 0:
                out.append(item & 0xFF)
            else:
                ranges = (
                    (0, 255, 0xCC, ">B"),
                    (0, 65535, 0xCD, ">H"),
                    (0, 2**32 - 1, 0xCE, ">I"),
                    (0, 2**64 - 1, 0xCF, ">Q"),
                    (-128, -1, 0xD0, ">b"),
                    (-32768, -1, 0xD1, ">h"),
                    (-(2**31), -1, 0xD2, ">i"),
                    (-(2**63), -1, 0xD3, ">q"),
                )
                for low, high, tag, fmt in ranges:
                    if low <= item <= high:
                        out.extend(bytes([tag]) + struct.pack(fmt, item))
                        break
                else:
                    raise ValueError("Integer exceeds MessagePack range")
        elif isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("Non-finite MessagePack number")
            out.extend(b"\xcb" + struct.pack(">d", item))
        elif isinstance(item, (str, bytes, bytearray, memoryview)):
            raw = item.encode("utf-8") if isinstance(item, str) else bytes(item)
            if len(raw) > max_bytes:
                raise ValueError("MessagePack value exceeds size limit")
            if isinstance(item, str):
                length((0xD9, 0xDA, 0xDB), len(raw), (0xA0, 32))
            else:
                length((0xC4, 0xC5, 0xC6), len(raw))
            out.extend(raw)
        elif isinstance(item, (list, tuple)):
            if len(item) > max_bytes:
                raise ValueError("MessagePack array exceeds size limit")
            length((None, 0xDC, 0xDD), len(item), (0x90, 16))
            for child in item:
                pack(child, depth + 1)
        elif isinstance(item, dict):
            if len(item) > max_bytes // 2:
                raise ValueError("MessagePack map exceeds size limit")
            length((None, 0xDE, 0xDF), len(item), (0x80, 16))
            for key, child in item.items():
                pack(key, depth + 1)
                pack(child, depth + 1)
        else:
            raise TypeError("Unsupported MessagePack type: " + type(item).__name__)
        if len(out) > max_bytes:
            raise ValueError("MessagePack message exceeds size limit")

    pack(value)
    return bytes(out)


def mp_unpack(data: bytes | bytearray | memoryview, max_bytes: int = MAX_MESSAGE_BYTES) -> Any:
    """Decode one bounded value; reject truncation, trailing data and deep nesting."""
    if len(data) > max_bytes:
        raise ValueError("MessagePack message exceeds size limit")
    source = memoryview(bytes(data))
    offset = 0

    def take(count: int) -> memoryview:
        nonlocal offset
        if count < 0 or count > len(source) - offset:
            raise ValueError("Truncated MessagePack value")
        part = source[offset : offset + count]
        offset += count
        return part

    def number(fmt: str) -> Any:
        return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]

    def collection(count: int, is_map: bool, depth: int) -> Any:
        if count * (2 if is_map else 1) > len(source) - offset:
            raise ValueError("Truncated MessagePack collection")
        if not is_map:
            return [unpack(depth + 1) for _ in range(count)]
        result: dict[Any, Any] = {}
        for _ in range(count):
            key = unpack(depth + 1)
            value = unpack(depth + 1)
            try:
                if key in result:
                    raise ValueError("Duplicate MessagePack map key")
                result[key] = value
            except TypeError as exc:
                raise ValueError("Invalid MessagePack map key") from exc
        return result

    def unpack(depth: int = 0) -> Any:
        if depth > MAX_DEPTH:
            raise ValueError("MessagePack nesting exceeds limit")
        tag = take(1)[0]
        if tag < 0x80:
            return tag
        if tag >= 0xE0:
            return tag - 0x100
        if 0x80 <= tag <= 0x8F:
            return collection(tag & 0x0F, True, depth)
        if 0x90 <= tag <= 0x9F:
            return collection(tag & 0x0F, False, depth)
        if 0xA0 <= tag <= 0xBF:
            return bytes(take(tag & 0x1F)).decode("utf-8")
        if tag == 0xC0:
            return None
        if tag in (0xC2, 0xC3):
            return tag == 0xC3
        if tag in _FIXED:
            value = number(_FIXED[tag])
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Non-finite MessagePack number")
            return value
        if tag in (0xC4, 0xC5, 0xC6, 0xD9, 0xDA, 0xDB):
            fmt = {
                0xC4: ">B",
                0xC5: ">H",
                0xC6: ">I",
                0xD9: ">B",
                0xDA: ">H",
                0xDB: ">I",
            }[tag]
            raw = bytes(take(number(fmt)))
            return raw if tag in (0xC4, 0xC5, 0xC6) else raw.decode("utf-8")
        if tag in (0xDC, 0xDD, 0xDE, 0xDF):
            count = number(">H" if tag in (0xDC, 0xDE) else ">I")
            return collection(count, tag in (0xDE, 0xDF), depth)
        raise ValueError("Unsupported MessagePack tag: 0x%02x" % tag)

    value = unpack()
    if offset != len(source):
        raise ValueError("Trailing bytes after MessagePack value")
    return value


class WS:
    """RFC 6455 binary client; no reconnect, replay or application-side actions."""

    def __init__(
        self,
        host: str,
        port: int,
        timeout: float = 8.0,
        path: str = "/",
        max_message_bytes: int = MAX_MESSAGE_BYTES,
    ) -> None:
        if not isinstance(host, str) or not host or any(char in host for char in "\r\n /"):
            raise ValueError("Invalid WebSocket host")
        if not path.startswith("/") or any(char in path for char in "\r\n "):
            raise ValueError("Invalid WebSocket path")
        self.max_message_bytes = max_message_bytes
        self._buffer = b""
        self._closed = False
        self.sock = socket.create_connection((host, port), timeout)
        try:
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            request = (
                f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\n"
                "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            )
            self.sock.sendall(request.encode("ascii"))
            head = b""
            deadline = time.monotonic() + timeout
            while b"\r\n\r\n" not in head:
                self._remaining(deadline)
                block = self.sock.recv(4096)
                if not block:
                    raise ConnectionError("WebSocket handshake closed")
                head += block
                if len(head) > 16384:
                    raise ConnectionError("WebSocket handshake exceeds size limit")
            head, self._buffer = head.split(b"\r\n\r\n", 1)
            lines = head.decode("iso-8859-1").split("\r\n")
            status = lines[0].split(" ", 2)
            if len(status) < 2 or status[1] != "101":
                raise ConnectionError("WebSocket handshake refused")
            headers: dict[str, str] = {}
            for line in lines[1:]:
                name, separator, value = line.partition(":")
                if not separator:
                    raise ConnectionError("Invalid WebSocket response header")
                name = name.strip().lower()
                if name in headers:
                    headers[name] += "," + value.strip()
                else:
                    headers[name] = value.strip()
            expected = base64.b64encode(
                hashlib.sha1(
                    (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")
                ).digest()
            ).decode("ascii")
            if (
                headers.get("sec-websocket-accept") != expected
                or headers.get("upgrade", "").lower() != "websocket"
                or "upgrade"
                not in [word.strip().lower() for word in headers.get("connection", "").split(",")]
                or headers.get("sec-websocket-extensions")
            ):
                raise ConnectionError("Invalid WebSocket upgrade response")
            self.sock.settimeout(timeout)
        except BaseException:
            self.sock.close()
            self._closed = True
            raise

    def _remaining(self, deadline: float | None) -> None:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("WebSocket response timed out")
            self.sock.settimeout(remaining)

    def _read(self, count: int, deadline: float | None) -> bytes:
        if count > self.max_message_bytes:
            raise ValueError("WebSocket frame exceeds size limit")
        while len(self._buffer) < count:
            self._remaining(deadline)
            block = self.sock.recv(min(65536, count - len(self._buffer)))
            if not block:
                raise ConnectionError("WebSocket connection closed")
            self._buffer += block
        data, self._buffer = self._buffer[:count], self._buffer[count:]
        return data

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self._closed:
            raise ConnectionError("WebSocket connection is closed")
        size = len(payload)
        if size > self.max_message_bytes:
            raise ValueError("WebSocket message exceeds size limit")
        head = bytearray([0x80 | opcode])
        if size < 126:
            head.append(0x80 | size)
        elif size <= 0xFFFF:
            head.extend(b"\xfe" + struct.pack(">H", size))
        else:
            head.extend(b"\xff" + struct.pack(">Q", size))
        mask = os.urandom(4)
        self.sock.sendall(
            bytes(head)
            + mask
            + bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
        )

    def send_binary(self, payload: bytes | bytearray | memoryview) -> None:
        self._send_frame(0x2, bytes(payload))

    def recv(self) -> bytes:
        """Read one message within the current socket timeout, including fragments."""
        timeout = self.sock.gettimeout()
        deadline = None if timeout is None else time.monotonic() + timeout
        message = bytearray()
        started = False
        try:
            while True:
                b0, b1 = self._read(2, deadline)
                fin, opcode, size = bool(b0 & 0x80), b0 & 0x0F, b1 & 0x7F
                if b0 & 0x70 or b1 & 0x80:
                    raise ValueError("Unsupported WebSocket frame flags")
                if size == 126:
                    size = struct.unpack(">H", self._read(2, deadline))[0]
                elif size == 127:
                    size = struct.unpack(">Q", self._read(8, deadline))[0]
                if opcode >= 8 and (not fin or size > 125):
                    raise ValueError("Invalid WebSocket control frame")
                if size > self.max_message_bytes:
                    raise ValueError("WebSocket frame exceeds size limit")
                payload = self._read(size, deadline)
                if opcode == 0x8:
                    raise ConnectionError("WebSocket peer closed the connection")
                if opcode == 0x9:
                    self._send_frame(0xA, payload)
                    continue
                if opcode == 0xA:
                    continue
                if opcode in (0x1, 0x2):
                    if started:
                        raise ValueError("Interleaved WebSocket messages")
                    started = True
                elif opcode != 0x0 or not started:
                    raise ValueError("Unexpected WebSocket opcode")
                if len(message) + len(payload) > self.max_message_bytes:
                    raise ValueError("WebSocket message exceeds size limit")
                message.extend(payload)
                if fin:
                    return bytes(message)
        finally:
            if not self._closed:
                self.sock.settimeout(timeout)

    def close(self) -> None:
        """Close transport only. Never translates close into a robot command."""
        if not self._closed:
            try:
                self._send_frame(0x8, b"")
            except OSError:
                pass
            finally:
                self._closed = True
                self.sock.close()
