"""One Cartesian world or local step at the measured KSystem EE, or one binary jaw command."""
import math
from pose_frames import relative_pose, quat_mul


def validate(step):
    if type(step) is not dict or set(step) != {"arm", "axis", "amount", "frame"}:
        raise ValueError("Expected one arm, axis and signed step")
    arm, axis, amount = step["arm"], step["axis"], step["amount"]
    if step["frame"] not in ("world","local") or arm not in ("left","right") or type(amount) is not int:
        raise ValueError("Invalid arm or step")
    if axis in ("x","y","z") and 1 <= abs(amount) <= 100:
        return
    if axis in ("roll","pitch","yaw") and abs(amount) in (1,5,15):
        return
    if axis == "grip" and amount in (-1,1):
        return
    raise ValueError("Unknown step")


def make_request(step, info):
    validate(step)
    arm = int(step["arm"] == "right")
    axis, amount = step["axis"], step["amount"]
    if axis == "grip":
        return {"SetGripperReq":dict(arm_id=arm, angle=100.0 if amount>0 else 0.0,
                     delta_angle=None, max_current=None, timeout=3.0, check=True)}
    feedback=info["arms"][arm]
    ee=list(feedback["ee_xquat_in_base"])
    if axis in ("x","y","z"):
        offset=[0.,0.,0.,0.]
        offset["xyz".index(axis)] = amount/1000.
        if step["frame"]=="local":
            x,y,z,w=ee[3:]
            offset=quat_mul(quat_mul(ee[3:],offset),[-x,-y,-z,w])
        ee[:3]=[p+d for p,d in zip(ee[:3],offset)]
    else:
        half=math.radians(amount)*.5
        delta=[0.,0.,0.,math.cos(half)]
        delta[("roll","pitch","yaw").index(axis)] = math.sin(half)
        ee[3:] = quat_mul(delta,ee[3:]) if step["frame"]=="world" else quat_mul(ee[3:],delta)
    goal=relative_pose(info["arm_base_xquat_in_base"],ee)
    return {"XquatMoveReq":dict(arm_id=arm,target_xyz=goal[:3],target_quat=goal[3:],
        position_frame="arm_base_link", orientation_frame="arm_base_link",ik_domain="arm_only",
        motion_planning=True,interpolation="linear",execution_policy="enqueue",completion_policy="settled",
        gpos=[],rotation_weights=[],force_threshold=[],q_ref=feedback["qpos"],locked_joints=[])}


def run_stream():
    """Runs in memory on X1. Only discrete, user-selected steps are understood."""
    import json, sys, select
    from native import Native, check_idle, DispatchRejected
    n=Native()
    def emit(data):
        print(json.dumps(dict(data,server_boot_id=n.boot)),flush=True)
    try:
        emit(dict(event="ready",channel="action"))
        while True:
            if not select.select([sys.stdin],[],[],.5)[0]:
                n.request("get_status", timeout=3)
                emit(dict(event="heartbeat"))
                continue
            line=sys.stdin.readline()
            if not line:break
            cmd=json.loads(line)
            if cmd.get("close"):break
            key=cmd["id"]
            if (cmd["expected_boot"]!=n.boot or cmd["method"]!="step" or not cmd["write"]
                    or not cmd.get("confirm_dispatch")):
                raise ValueError("Invalid step request")
            status=n.request("get_status")
            info=n.request("get_robot_info")
            try:
                check_idle(status,info)
                params=make_request(cmd["params"],info)
            except (RuntimeError,ValueError) as exc:
                emit(dict(event="not_executed",id=key,reason=str(exc)))
                continue
            emit(dict(id=key,event="preflight_ok"))
            if not select.select([sys.stdin],[],[],1)[0]:
                raise TimeoutError("Step permission expired")
            reply=json.loads(sys.stdin.readline())
            if reply != dict(id=key,boot=n.boot,commit=True):
                emit(dict(event="not_executed",id=key,reason="Step cancelled before dispatch"))
                continue
            try:
                result=n.request("execute_manipulation",params,write=True,timeout=cmd["timeout"],
                                 emit=lambda v:emit(dict(v,id=key)))
                emit(dict(event="result",id=key,data=result))
            except DispatchRejected as exc:
                emit(dict(event="not_executed",id=key,reason=str(exc)))
    except Exception as exc:
        emit(dict(event="error",error=str(exc)))
    finally:
        n.close()


if __name__ == "__main__":
    run_stream()
