"""Visual tool-call smoke test. No code evaluation, no dispatch and no motion."""
import argparse
import time
from pathlib import Path
import base64
import io
import json
from urllib.request import Request, urlopen
import numpy as np
from observe import observe_rgbd

TOOLS = [{"type": "function", "function": {
    "name": "python", "description": "Request Python code to inspect the RGB views.",
    "parameters": {"type": "object", "properties": {"code": {"type": "string"}},
                   "required": ["code"]}}}]


def request_body(images, info, instruction):
    views = []
    for name, image in images.items():
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        value = base64.b64encode(buf.getvalue()).decode("ascii")
        views.extend([{"type": "text", "text": f"{name} {image.width}x{image.height}"},
                      {"type": "image_url", "image_url": {"url": "data:image/png;base64," + value}}])
    return dict(model="Riemann-RUA-27B", messages=[
        {"role": "system", "content": (
            "You inspect a real X1 robot scene using a python tool. For this observation-only "
            "turn propose one call to robot.look(cams='head', marks=...) or "
            "robot.find(cam, at=(x,y)) to inspect the requested object. Coordinates are "
            "original image pixels from top left. Do not move, grasp, or issue shell commands. "
            "EE poses use the robot base frame (forward, left, up), metres and xyzw. "
            "These are not calibrated grasp points. Gripper opening: 1 open, 0 closed.")},
        {"role": "user", "content": [{"type": "text", "text": instruction+"\n"+json.dumps(info["arms"])}] + views}],
        tools=TOOLS, tool_choice="required", temperature=0, max_tokens=4096,
        chat_template_kwargs={"enable_thinking": True})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("instruction")
    ap.add_argument("--send", action="store_true", help="Send the three RGB frames and arm state through the local SSH forward")
    ap.add_argument("--save", type=Path, help="New local directory for this observation and raw reply")
    ap.add_argument('--rgbd', action='store_true', help=argparse.SUPPRESS)  # older commands
    args = ap.parse_args()
    images, info, packet = observe_rgbd()
    body = json.dumps(request_body(images, info, args.instruction)).encode()
    print("sequence", info["sequence"], "image sizes", [i.size for i in images.values()], "bytes", len(body))
    if args.save:
        args.save.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(args.save/'head.npz', **packet)
        for name, image in images.items():
            image.save(args.save / (name + ".png"))
        (args.save / "observation.json").write_text(json.dumps(info, indent=2))
        (args.save / "request.json").write_bytes(body)
    if not args.send:
        print("Local check only. No frames sent to H20.")
        return
    req = Request("http://127.0.0.1:18380/v1/chat/completions", data=body,
                  headers={"Content-Type": "application/json"})
    start = time.monotonic()
    with urlopen(req, timeout=600) as response:
        result = json.load(response)
    elapsed = time.monotonic() - start
    choice = result["choices"][0]
    print("seconds", round(elapsed, 2), "finish", choice["finish_reason"], "usage", result.get("usage"))
    if args.save:
        (args.save / "reply.json").write_text(json.dumps(dict(elapsed_s=elapsed, response=result), indent=2))
    msg = choice["message"]
    print("Response only, nothing executed:", repr(msg.get("tool_calls") or msg.get("content")))


if __name__ == "__main__":
    main()
