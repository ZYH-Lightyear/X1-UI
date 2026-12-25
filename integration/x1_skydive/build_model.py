"""Offline one-time conversion from the X1 Host visual URDF. Requires numpy & fast-simplification."""
import sys,json,struct
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import fast_simplification

here=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else here.parents[1]
model=root/'work/official/ksystem-host/robot_models/HB200s_v3_26w42_3d'
tree=ET.parse(model/'urdf/robot.urdf')
meshes={}
links={}
binary=bytearray()
def vec(node,key):
    return [float(i) for i in node.get(key).split()]
for link in tree.findall('link'):
    visual=link.find('visual')
    if visual is None:continue
    assert not any(vec(visual.find('origin'),'xyz')+vec(visual.find('origin'),'rpy'))
    name=Path(visual.find('geometry/mesh').get('filename')).name
    links[link.get('name')]=name
    if name in meshes:continue
    data=(model/'meshes'/name).read_bytes()
    count=struct.unpack_from('<I',data,80)[0]
    v=np.ndarray((count,3,3),dtype='<f4',buffer=data,offset=96,strides=(50,12,4))
    vertices,idx=np.unique(v.reshape(-1,3).round(6),axis=0,return_inverse=True)
    n=3600 if not name.startswith('claw') else 1100
    points,faces=fast_simplification.simplify(vertices.astype('float64'),idx.reshape(-1,3).astype('int32'),target_count=min(n,count-1))
    meshes[name]=[len(binary),len(points),faces.size]
    binary.extend(points.astype('<f4').tobytes())
    binary.extend(faces.astype('<u2').tobytes())
    binary.extend(bytes((-len(binary))%4))
joints=[]
for j in tree.findall('joint'):
    a=j.find('axis')
    joints.append(dict(name=j.get('name'),parent=j.find('parent').get('link'),child=j.find('child').get('link'),
        xyz=vec(j.find('origin'),'xyz'),rpy=vec(j.find('origin'),'rpy'),axis=vec(a,'xyz') if a is not None and j.get('type')!='fixed' else None))
(here/'static/model.bin').write_bytes(binary)
(here/'static/model.json').write_text(json.dumps(dict(meshes=meshes,links=links,joints=joints)))
print(len(binary),len(links),len(joints))
