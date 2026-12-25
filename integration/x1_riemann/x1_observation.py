"""Encode X1 RGB, registered head depth and joint feedback for the X1 session."""
import json
import numpy as np
from PIL import Image
from cameras import WORLD_FROM_BASE, from_pose
from x1_codec import EE_GRASP, ARMS

def export(folder, task, robot):
    folder.mkdir(parents=True,exist_ok=True)
    obs=robot.obs
    data=dict(instruction=task,arms={},cameras={})
    for i,arm in enumerate(ARMS):
        read=obs['arms'][arm]
        tcp=WORLD_FROM_BASE @ from_pose(read['base_T_ee_xyz_m_xyzw']) @ EE_GRASP
        data['arms'][arm]=dict(tcp=tcp.tolist(),joints=obs['joints'][8*i:8*i+7],
                                opening=read['opening'],holding=read['grasped'])
    for name,image in robot.images.items():
        cam=robot.cams[name]
        scale=min(640/image.width,480/image.height)
        w,h=round(image.width*scale),round(image.height*scale)
        x,y=(640-w)//2,(480-h)//2
        frame=Image.new('RGB',(640,480))
        frame.paste(image.resize((w,h),Image.Resampling.LANCZOS),(x,y))
        frame.save(folder/(name+'.png'))
        sx,sy=w/image.width,h/image.height
        resize=np.array([[sx,0,x+(sx-1)/2],[0,sy,y+(sy-1)/2],[0,0,1]])
        data['cameras'][name]=dict(K=(resize@cam.K).tolist(),T=cam.world_T_camera.tolist())
        if name=='head' and robot.depth is not None:
            # Use the exact RGB content rectangle, excluding letterbox padding.
            # The matching raw packet stays on the Mac. Only the depth raster goes to the tool.
            np.save(folder/'head_mm.npy',robot.depth['mm'],allow_pickle=False)
            data['head_depth']=dict(rect=[x,y,w,h],stamp=int(robot.depth['stamp']))
    (folder/'observation.json').write_text(json.dumps(data,ensure_ascii=False))
