"""Offline only. Compare the two robots' geometry and trace actions to the KSystem wire format."""
import json
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as R

import bridge as b


def vector(item, key):
    return np.fromstring(item.attrib[key], sep=" ")


def mj(item):
    return R.from_quat(np.roll(vector(item, "quat"), -1)).as_matrix()


def geometry():
    yam = ET.parse(b.SOURCE / "serving/sglang/omni_yam/data/mujoco/yam/yam_box_visual.xml")
    urdf = b.ROOT / "work/ksystem-offline-ik/input/model/urdf"
    visual = ET.parse(urdf / "robot.urdf")
    capsule = ET.parse(urdf / "robot_collision_capsule.urdf")
    results = {}
    for side in b.SIDES:
        def node(name):
            return yam.find(f".//*[@name='{side}{name}']")

        def joint(tree, name):
            return tree.find(f"joint[@name='{side[0]}_{name}']/origin")

        def rot(item):
            return R.from_euler("xyz", vector(item, "rpy")).as_matrix()

        site = mj(node("_grasp_site"))
        slide = site.T @ mj(node("_link_left_finger")) @ vector(node("_left_finger"), "axis")
        cam = site.T @ mj(node("_camera_d405")) @ mj(node("_camera_frame")) @ mj(node(""))
        ee = joint(visual, "ee_fixed_joint")
        mirror = rot(joint(visual, "claw_mirror_joint")) if side == "right" else np.eye(3)
        ref = joint(capsule, "ee_fixed_joint")
        np.testing.assert_allclose(mirror @ rot(ee), rot(ref), atol=1e-9)
        np.testing.assert_allclose(mirror @ vector(ee, "xyz"), vector(ref, "xyz"), atol=1e-9)
        axis = rot(ee).T @ (vector(joint(visual, "claw_r_joint"), "xyz")
                             - vector(joint(visual, "claw_l_joint"), "xyz"))
        results[side] = dict(yam_opening_axis=slide.round(6).tolist(),
                             yam_image_right=cam[:, 0].round(6).tolist(),
                             x1_opening_axis=(axis / np.linalg.norm(axis)).round(6).tolist())
    return results


def check(info, frames, rows):
    anchor = b.Anchor(info, frames)
    req = anchor.preview(rows)["native_request"]["DualFollowXquatTrajectoryReq"]
    assert req["position_frame"] == req["orientation_frame"] == "arm_base_link"
    base = b.matrix_from_pose7(info["arm_base_xquat_in_base"])
    metrics = []
    for j in range(2):
        initial = b.matrix_from_pose7(info["arms"][j]["ee_xquat_in_base"])
        for row, pose in zip(rows, req[f"xquats_{j}"], strict=True):
            arm = row[j*10:j*10+10]
            target = base @ b.matrix_from_pose7(pose)
            # Both tested profiles have zero TCP offsets and aligned world axes.
            delta = b.EefPoseController._rot6d_to_matrix(arm[3:9], "audit")
            residual = (delta @ initial[:3, :3]).T @ target[:3, :3]
            metrics.append([np.linalg.norm(target[:3, 3]-initial[:3, 3]-arm[:3])*1000,
                            np.degrees(R.from_matrix(residual).magnitude())])
    return np.max(metrics, axis=0)


def main():
    info = b.load_sample(b.SAMPLE)[0]
    forward = json.loads((b.ROOT / "work/calibration-positioning/flex-final-readback.json")
                         .read_text())["samples"][0]["data"]
    rows = np.zeros((5, 20))
    for j, sign in enumerate((1, -1)):
        rows[:3, 10*j:10*j+3] = np.eye(3)*.01*sign
        for row, angle in zip(rows, ([0]*3, [0]*3, [0]*3, [10, 0, 0], [0, 10, -10]), strict=True):
            delta = R.from_euler("xyz", np.array(angle)*sign, degrees=True).as_matrix()
            row[10*j+3:10*j+9] = delta[:, :2].T.ravel()
    saved = np.array(json.loads((b.SOURCE.parent / "hf-cup-warm/actions.json").read_text()))
    report = {"geometry": geometry()}
    for file in ["frames.identity.json", "frames.json"]:
        frames = json.loads((b.HERE / file).read_text())
        errors = [check(sample, frames, block) for sample in (info, forward) for block in (rows, saved)]
        state = b.Anchor(forward, frames).state.reshape(2, 10)
        axis_errors = {}
        for side in b.SIDES:
            geom = report["geometry"][side]
            tool = b.matrix_from_pose7(frames["ee_from_grasp"][side])
            axis = tool[:3, :3] @ geom["yam_opening_axis"]
            cosine = abs(axis @ geom["x1_opening_axis"])
            axis_errors[side] = round(float(np.degrees(np.arccos(np.clip(cosine, 0, 1)))), 6)
        report[file] = dict(opening_axis_error_degrees=axis_errors,
                            forward_grasp_x_in_base=state[:, 3:6].astype(float).round(4).tolist(),
                            max_error_mm_deg=np.max(errors, axis=0).tolist())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
