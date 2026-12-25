"""Read-only audit of one archived red-on-blue episode, no robot connection."""
import json
import numpy as np
from PIL import Image
from cameras import WORLD_FROM_BASE, base_arm
from console import RUNS, episode
from depth import point
from robot import did_execute

folder = RUNS/'task-20261224-202758-502653'


def main():
    steps = episode(folder)['steps']
    snapshot = folder/steps[0]['sequence']
    joints = json.loads((snapshot/'observation.json').read_text())['joints']
    with Image.open(snapshot/'head.png') as rgb, np.load(snapshot/'head.npz') as data:
        for uv in [(201,68),(168,76),(160,59),(143,85),(180,90),(201,90),(230,90)]:
            xyz = point(data,joints,uv,rgb.size).xyz
            print(uv,'RGB',rgb.getpixel(uv),'world mm',np.round(np.array(xyz)*1000,2))
    for i,s in enumerate(steps,1):
        result = s.get('result',{})
        packet = result.get('request',{})
        if 'SetGripperReq' in packet:
            print(i,'gripper old',result['executed'],'corrected',did_execute(packet,result['receipt']['result']),
                  'holding',result['holding'],'opening',round(result['opening'],4))
        if 'XquatMoveReq' in packet:
            move = packet['XquatMoveReq']
            obs = json.loads((folder/s['sequence']/'observation.json').read_text())
            target = np.array([s['arguments'][k] for k in 'xyz'])
            base = base_arm(obs['joints']) @ np.r_[move['target_xyz'],1]
            reconstructed = (WORLD_FROM_BASE @ base)[:3]  # Current nominal grasp offset = 0
            print(i,'world',target,'base_link',np.round(base[:3],6),'arm_base_link',np.round(move['target_xyz'],6),
                  'roundtrip mm',round(np.linalg.norm(reconstructed-target)*1000,4),
                  'EE error mm', np.round(1000*(np.array(result['at'])-target),3),
                  'norm mm',round(np.linalg.norm(np.array(result['at'])-target)*1000,3))
    last=steps[-1]
    print('Final turn',last['arguments'],'state',last['state']['left']['at'],'has result', 'result' in last)
    print('Recent 12 tools', [s['tool'] for s in steps[-13:-1]])


if __name__ == '__main__':
    main()
