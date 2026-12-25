"""Keep ordered, exact images from the vLLM HTTP body, including repeated context."""

import base64
import hashlib
import json
from pathlib import Path


def collect(path, sent):
    req = json.loads(path.read_bytes())
    keys = []
    payload = {}
    for message in req["messages"]:
        parts = message["content"]
        if not isinstance(parts, list):
            continue
        for part in parts:
            if part.get("type") != "image_url":
                continue
            prefix, sep, b64 = part["image_url"]["url"].partition(",")
            ext = {"data:image/jpeg;base64": "jpg", "data:image/png;base64": "png"}.get(
                prefix
            )
            if not ext or not sep:
                raise ValueError("Unsupported model image encoding")
            key = hashlib.sha256(b64.encode()).hexdigest() + "." + ext
            keys.append(key)
            if key not in sent:
                payload[key] = b64
                sent.add(key)
    return dict(turn=int(path.parent.name.split("-")[-1]), images=keys, payload=payload)


def save(run, event):
    folder = run / "model-images"
    folder.mkdir(exist_ok=True)
    for key, content in event["payload"].items():
        digest = hashlib.sha256(content.encode()).hexdigest()
        if key not in (digest + ".jpg", digest + ".png"):
            raise ValueError("Image digest mismatch")
        (folder / key).write_bytes(base64.b64decode(content, validate=True))
    path = folder / f"{int(event['turn']):06d}.json"
    path.with_suffix(".tmp").write_text(json.dumps(event["images"]))
    path.with_suffix(".tmp").replace(path)


def index_requests(run):
    sent = set()
    for request in sorted(
        (run / "official").glob("*/model/attempt-*/request.raw.json")
    ):
        save(run, collect(request, sent))


if __name__ == "__main__":
    import sys

    index_requests(Path(sys.argv[1]))
