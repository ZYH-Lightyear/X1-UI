"""Read X1 Control feedback and wrist RGB, plus a matched head RGB-D snapshot."""
import base64
import io
import json
import urllib.request
from PIL import Image
import depth
from x1_codec import head_image

CAMS = {"ego": "head", "left": "left_wrist", "right": "right_wrist"}


def observe(*, head=None):
    """Monitor-only callers may omit head. Model observations use observe_rgbd()."""
    with urllib.request.urlopen("http://127.0.0.1:8787/monitor", timeout=4) as response:
        data = json.load(response)
    images, ages = {}, {}
    for source, name in CAMS.items():
        if name == "head" and head is not None:
            images[name] = head
            ages[name] = None
            continue
        jpeg = base64.b64decode(data["frames"][source].split(",", 1)[-1])
        with Image.open(io.BytesIO(jpeg)) as image:
            images[name] = image.convert("RGB")
        ages[name] = data["ages"][source]
    arms = {}
    for name, arm in zip(("left", "right"), data["arms"]):
        arms[name] = {"base_T_ee_xyz_m_xyzw": arm["pose"],
                      "opening": arm["jaw"] / 100.0, "grasped": arm["grasped"],
                      "running": arm["running"]}
    return images, dict(arms=arms, joints=data["joints"], sequence=data["sequence"], age_s=data["age"],
                        image_age_s=ages, ready=data["ready"], busy=data["busy"])


def observe_rgbd():
    packet = depth.capture()
    # Keep the model's head pixel grid independent of wrist resolution.
    images, info = observe(head=head_image(packet))
    info["head_pair_timestamp_ns"] = int(packet["stamp"])
    info["depth_source"] = "head"
    info["depth_size_wh"] = list(packet["mm"].shape[::-1])
    return images, info, packet


if __name__ == "__main__":
    pictures, info, _ = observe_rgbd()
    print(json.dumps(dict(info, resolution={k: v.size for k, v in pictures.items()}), indent=2))
