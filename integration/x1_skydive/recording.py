"""Append browser WebM chunks to local files independently of robot sessions."""
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import threading
import time

DIRECTORY = Path.home() / "Movies" / "X1 Control"
MAX_CHUNK = 16 * 1024 * 1024
_lock = threading.Lock()


def create():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    name = time.strftime("X1-Control-%Y%m%d-%H%M%S-") + secrets.token_hex(12)
    path = DIRECTORY / (name + ".partial.webm")
    path.touch(mode=0o600, exist_ok=False)
    return dict(name=name, directory=str(DIRECTORY))


def save(name, offset, data):
    if not re.fullmatch(r"X1-Control-[0-9]{8}-[0-9]{6}-[a-f0-9]{24}", name) or offset < 0:
        raise ValueError("Invalid recording")
    path = DIRECTORY / (name + ".partial.webm")
    final = DIRECTORY / (name + ".webm")
    with _lock:
        if not data and final.exists():
            return dict(path=str(final))
        with path.open("r+b") as f:
            size = f.seek(0, os.SEEK_END)
            if not data:
                if not offset or size != offset:
                    raise ValueError("Incomplete recording")
            else:
                if offset == 0 and not data.startswith(b"\x1a\x45\xdf\xa3"):
                    raise ValueError("Expected WebM header")
                # A retry after a lost response or a short disk write must not duplicate bytes.
                if not offset <= size <= offset + len(data):
                    raise ValueError("Unexpected recording offset")
                f.seek(offset)
                if f.read() != data[:size-offset]:
                    raise ValueError("Recording data mismatch")
                f.seek(size)
                f.write(data[size-offset:])
                f.flush()
                os.fsync(f.fileno())
                return dict(offset=f.tell())
        path.rename(final)
    # The original stream is already playable. Index a separate copy for seeking.
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        threading.Thread(target=_index, args=(ffmpeg, final), daemon=True).start()
    return dict(path=str(final))


def _index(ffmpeg, final):
    temp = final.with_name("." + final.stem + ".index.webm")
    try:
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-n", "-i",
                        str(final), "-c", "copy", str(temp)], check=True, timeout=180)
        temp.chmod(0o600)
        if temp.stat().st_size:
            temp.replace(final)
    except (OSError, subprocess.SubprocessError) as exc:
        print("Kept original WebM:", exc, flush=True)
    finally:
        temp.unlink(missing_ok=True)
