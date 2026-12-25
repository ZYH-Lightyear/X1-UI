"""Append browser WebM chunks to local files independently of robot sessions."""

from __future__ import annotations

import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import threading
import time
from typing import Any


ENV_RECORDINGS_DIR = "X1_CONTROL_RECORDINGS_DIR"
MAX_CHUNK = 16 * 1024 * 1024
_RECORDING_NAME_RE = re.compile(r"X1-Control-[0-9]{8}-[0-9]{6}-[a-f0-9]{24}")
_WEBM_EBML_MAGIC = b"\x1a\x45\xdf\xa3"
_lock = threading.Lock()


def default_recordings_dir() -> Path:
    override = os.environ.get(ENV_RECORDINGS_DIR, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / "Movies" / "X1 Control"


def create(directory: Path | None = None) -> dict[str, str]:
    target_dir = directory if directory is not None else default_recordings_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    name = time.strftime("X1-Control-%Y%m%d-%H%M%S-") + secrets.token_hex(12)
    path = target_dir / f"{name}.partial.webm"
    path.touch(mode=0o600, exist_ok=False)
    return {"name": name, "directory": str(target_dir)}


def save(
    name: str,
    offset: int,
    data: bytes,
    *,
    directory: Path | None = None,
    index_async: bool = True,
) -> dict[str, Any]:
    if not _RECORDING_NAME_RE.fullmatch(name) or offset < 0:
        raise ValueError("Invalid recording")
    target_dir = directory if directory is not None else default_recordings_dir()
    path = target_dir / f"{name}.partial.webm"
    final = target_dir / f"{name}.webm"
    with _lock:
        if not data and final.exists():
            return {"path": str(final)}
        with path.open("r+b") as handle:
            size = handle.seek(0, os.SEEK_END)
            if not data:
                if not offset or size != offset:
                    raise ValueError("Incomplete recording")
            else:
                if offset == 0 and not data.startswith(_WEBM_EBML_MAGIC):
                    raise ValueError("Expected WebM header")
                # A retry after a lost response or short write must not duplicate bytes.
                if not (offset <= size <= offset + len(data)):
                    raise ValueError("Unexpected recording offset")
                handle.seek(offset)
                if handle.read() != data[: size - offset]:
                    raise ValueError("Recording data mismatch")
                handle.seek(size)
                handle.write(data[size - offset :])
                handle.flush()
                os.fsync(handle.fileno())
                return {"offset": handle.tell()}
        path.rename(final)

    if index_async:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            threading.Thread(target=_index, args=(ffmpeg, final), daemon=True).start()
    return {"path": str(final)}


def _index(ffmpeg: str, final: Path) -> None:
    temp = final.with_name(f".{final.stem}.index.webm")
    try:
        subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-n",
                "-i",
                str(final),
                "-c",
                "copy",
                str(temp),
            ],
            check=True,
            timeout=180,
        )
        temp.chmod(0o600)
        if temp.stat().st_size:
            temp.replace(final)
    except (OSError, subprocess.SubprocessError) as exc:
        print("Kept original WebM:", exc, flush=True)
    finally:
        temp.unlink(missing_ok=True)
