"""One local camera recording per episode. The controller never waits for a video frame."""
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
import cv2
import numpy as np

from observe import observe

FPS = 2


def composite(images):
    head, left, right = (np.asarray(images[k]) for k in ('head','left_wrist','right_wrist'))
    return np.hstack((cv2.resize(head,(896,504)),
                      np.vstack([cv2.resize(v,(448,252)) for v in (left,right)])))


def atomic(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


class Recorder:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name='rua-record', daemon=True)
        self.meta = dict(status='starting', fps=FPS, frames=0, missing=0, start=time.time())

    def status(self, **update):
        self.meta.update(update)
        atomic(self.folder/'video.json', json.dumps(self.meta).encode())

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=15)

    def run(self):
        try:
            self.encode()
        except Exception as exc:
            print('Video recording failed:',exc,flush=True)
            try:
                self.status(status='failed', error=str(exc))
            except OSError:
                pass

    def encode(self):
        ffmpeg = shutil.which('ffmpeg') or '/opt/homebrew/bin/ffmpeg'
        part = self.folder/'capture.partial.mp4'
        target = self.folder/'cameras.mp4'
        wall, origin = time.time(), time.monotonic()
        self.status(start=wall, status='recording')
        with (self.folder/'ffmpeg.log').open('wb') as err:
            proc = subprocess.Popen([ffmpeg,'-nostdin','-v','warning','-y','-f','rawvideo',
                '-pixel_format','rgb24','-video_size','1344x504','-framerate',str(FPS),'-i','pipe:0',
                '-an','-c:v','libx264','-preset','veryfast','-tune','zerolatency','-crf','20',
                '-threads','2','-pix_fmt','yuv420p','-g',str(FPS*2),
                '-movflags','+frag_keyframe+empty_moov+default_base_moof',str(part)],
                stdin=subprocess.PIPE,stderr=err,start_new_session=True)
            empty = np.full((504,1344,3),[18,22,30],np.uint8)
            cv2.putText(empty,'Camera feed unavailable',(455,256),cv2.FONT_HERSHEY_SIMPLEX,1,(216,218,230),2)
            try:
                while not self.stop.is_set() or not self.meta['frames']:
                    try:
                        images, obs = observe()
                        frame = composite(images)
                        self.meta.update(sequence=obs['sequence'],ages=obs['image_age_s'],error=None)
                    except Exception as exc:
                        frame = empty
                        self.meta.update(error=str(exc)[:200])
                    elapsed = time.monotonic()-origin
                    index = round(elapsed*FPS)
                    while self.meta['frames'] < index:
                        proc.stdin.write(empty.tobytes())
                        self.meta['frames'] += 1
                        self.meta['missing'] += 1
                    proc.stdin.write(frame.tobytes())
                    self.meta['frames'] += 1
                    self.meta['missing'] += int(frame is empty)
                    ok,jpeg = cv2.imencode('.jpg',cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
                    if ok:
                        atomic(self.folder/'latest.jpg',jpeg.tobytes())
                    self.status(updated=time.time())
                    self.stop.wait(max(0,origin+self.meta['frames']/FPS-time.monotonic()))
            finally:
                proc.stdin.close()
                if proc.wait(timeout=8):
                    raise RuntimeError('ffmpeg encode failed; see ffmpeg.log')
            subprocess.run([ffmpeg,'-v','error','-y','-i',str(part),'-c','copy','-movflags',
                            '+faststart',str(target)],check=True,stderr=err,timeout=30)
            part.unlink()
            self.status(status='saved',duration=self.meta['frames']/FPS,end=time.time())


if __name__ == '__main__':
    import sys
    path = Path(sys.argv[1])
    path.mkdir(parents=True,exist_ok=True)
    with Recorder(path):
        time.sleep(5)
    print((path/'video.json').read_text())
