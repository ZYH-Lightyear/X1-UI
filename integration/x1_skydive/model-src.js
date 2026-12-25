import * as T from 'three';

export async function init(el,gizmo){
 const [meta,buf]=await Promise.all([fetch('/model.json').then(r=>r.json()),fetch('/model.bin?v=311').then(r=>r.arrayBuffer())]);
 const scene=new T.Scene(),cam=new T.OrthographicCamera(-1,1,1,-1,.01,80);
 const geo={},parts={},motors=[];
 const mat=(color,metalness=.19)=>new T.MeshStandardMaterial({color,metalness,roughness:.52,side:T.DoubleSide});
 const white=mat(0xd6e1ee), blue=mat(0x449de3), dark=mat(0x314056), black=mat(0x192632);
 const mesh=(g,m,parent)=>{const o=new T.Mesh(g,m);parent.add(o);return o};
 for(const [name,[offset,n,ic]] of Object.entries(meta.meshes)){
  const g=geo[name]=new T.BufferGeometry();
  g.setAttribute('position',new T.BufferAttribute(new Float32Array(buf,offset,3*n),3));
  g.setIndex(new T.BufferAttribute(new Uint16Array(buf,offset+n*12,ic),1));
  g.computeVertexNormals();
 }
 const group=name=>parts[name]??(parts[name]=new T.Group());
 const robot=group('base_link');scene.add(robot);
 for(const j of meta.joints){
  const mount=new T.Group();
  group(j.parent).add(mount);
  mount.position.fromArray(j.xyz);mount.rotation.set(...j.rpy,'ZYX');
  const child=group(j.child);mount.add(child);
  if(j.axis)motors.push([j.name,child,new T.Vector3(...j.axis)]);
 }
 const accents=[];
 for(const [name,file] of Object.entries(meta.links)){
  const color=name.includes('claw')?black:name==='b_link1'||name==='b_link4'||name.includes('link6')?dark:white;
  const obj=mesh(geo[file],color,group(name));
  if(/^[lr]_link[24]$/.test(name))accents.push([name,obj]);
 }
 const floor=new T.GridHelper(6,30,0x5d7994,0x536984);
 floor.rotation.x=Math.PI/2;floor.position.z=-.014;floor.material.transparent=true;floor.material.opacity=.47;scene.add(floor);
 const shadow=mesh(new T.CircleGeometry(.37,60),new T.MeshBasicMaterial({color:0x061124,transparent:true,opacity:.6}),scene);
 shadow.position.z=-.008;shadow.scale.y=.86;
 const light=(x,y,z,c,strength)=>{const l=new T.DirectionalLight(c,strength);l.position.set(x,y,z);scene.add(l)};
 scene.add(new T.HemisphereLight(0xe4f2ff,0x8697b8,1.55));
 light(4,-3,6,0xffffff,2.05);light(-3,2,4,0xbadfff,2.1);light(1,4,1,0xafdfff,.9);
 const canvas=document.createElement('canvas');el.append(canvas);
 const gl=canvas.getContext('webgl2',{antialias:true,alpha:true});
 const renderer=gl?new T.WebGLRenderer({canvas,context:gl,antialias:true,alpha:true}):null;
 const ctx=gizmo.getContext('2d');
 let az,alt,zoom,drag,drawFrame;
 function drawAxes(){
  ctx.clearRect(0,0,120,112);
  const colors=['#ff999d','#72f3bc','#88caff'];
  for(let k=0;k<3;k++){
   const vec=new T.Vector3().setComponent(k,1).transformDirection(cam.matrixWorldInverse);
   ctx.strokeStyle=ctx.fillStyle=colors[k];ctx.lineWidth=3;
   ctx.beginPath();ctx.moveTo(58,58);ctx.lineTo(58+vec.x*32,58-vec.y*32);ctx.stroke();
   ctx.font='bold 19px monospace';ctx.textAlign='center';ctx.fillText('XYZ'[k],58+vec.x*47,64-vec.y*47);
  }
 }
 function paint(){
  drawFrame=null;
  const w=el.clientWidth,h=el.clientHeight;
  if(!w||!h)return;
  const aspect=w/h,d=Math.max(.815,.75/aspect)/zoom;
  cam.left=-d*aspect;cam.right=d*aspect;cam.top=d;cam.bottom=-d;
  const h0=.72+(zoom-1)*.3;
  cam.position.set(5*Math.cos(az)*Math.cos(alt),5*Math.sin(az)*Math.cos(alt),h0+5*Math.sin(alt));
  cam.up.set(0,0,1);cam.lookAt(.07,0,h0);cam.updateProjectionMatrix();cam.updateMatrixWorld();
  if(renderer){
   renderer.setPixelRatio(Math.min(devicePixelRatio,2));
   renderer.setSize(w,h,false);renderer.render(scene,cam);
  }else softwareView(canvas,cam,robot,w,h);
  drawAxes();
 }
 function draw(){if(!drawFrame)drawFrame=requestAnimationFrame(paint)}
 function reset(){az=-.68;alt=.36;zoom=1;draw()}
 el.onpointerdown=e=>{drag=[e.clientX,e.clientY,az,alt];el.setPointerCapture(e.pointerId)};
 el.onpointermove=e=>{
  if(!drag)return;
  az=drag[2]-(e.clientX-drag[0])*.011;alt=Math.max(-1.4,Math.min(1.45,drag[3]+(e.clientY-drag[1])*.009));draw();
 };
 el.onlostpointercapture=el.onpointercancel=()=>drag=null;
 el.onwheel=e=>{e.preventDefault();zoom=Math.min(3,Math.max(.6,zoom*Math.exp(-e.deltaY*.001)));draw()};
 el.ondblclick=reset;
 new ResizeObserver(draw).observe(el);
 reset();
 function update(joints,arm){
  for(const [name,o] of accents)o.material=name[0]===arm[0]?blue:white;
  for(const [n,part,axis] of motors){
   const left=n[0]==='l',idx=Number(n.at(-1));
   let q;
   if(n.startsWith('b_'))q=joints[15+idx];
   else if(n.includes('_claw_')){
    if(n.includes('mirror'))continue;
    q=1.45*(joints[left?7:15]/100)*(n.includes('claw_r')?-1:1)*(n.endsWith('2')?-1:1);
   }else q=joints[(left?0:8)+idx-1];
   part.quaternion.setFromAxisAngle(axis,q);
  }
  draw()
 }
 return {reset,update};
}

// Flat-shaded CAD view for browsers without WebGL, from the same joint tree.
function softwareView(canvas,cam,root,w,h){
 canvas.width=w*1.4;canvas.height=h*1.4;
 const ctx=canvas.getContext('2d'),width=canvas.width,height=canvas.height;
 const z=new Float32Array(width*height).fill(2),rgba=ctx.createImageData(width,height);
 const view=new T.Matrix4().multiplyMatrices(cam.projectionMatrix,cam.matrixWorldInverse);
 root.updateMatrixWorld();
 root.traverse(obj=>{
  if(!obj.isMesh)return;
  const m=new T.Matrix4().multiplyMatrices(view,obj.matrixWorld);
  const g=obj.geometry,ids=g.index.array,pts=g.attributes.position,vs=[],color=obj.material.color.clone().convertLinearToSRGB();
  for(let i=0;i<pts.count;i++){
   const v=new T.Vector3().fromBufferAttribute(pts,i).applyMatrix4(m);
   v.x=(v.x+1)*width*.5;v.y=(1-v.y)*height*.5;vs.push(v)
  }
  for(let i=0;i<ids.length;i+=3){
   const a=vs[ids[i]],b=vs[ids[i+1]],c=vs[ids[i+2]];
   const bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y,area=bx*cy-cx*by;
   if(Math.abs(area)<.00001)continue;
   const lowX=Math.max(0,Math.ceil(Math.min(a.x,b.x,c.x))),hiX=Math.min(width-1,Math.max(a.x,b.x,c.x));
   const lowY=Math.max(0,Math.ceil(Math.min(a.y,b.y,c.y))),hiY=Math.min(height-1,Math.max(a.y,b.y,c.y));
   const scale=height*20/cam.top,dx=((b.z-a.z)*cy-(c.z-a.z)*by)*scale/area,dy=((c.z-a.z)*bx-(b.z-a.z)*cx)*scale/area;
   const f=255*(.51+.5*Math.max(0,(.8-dx*.25-dy*.56)/Math.hypot(1,dx,dy)));
   for(let y=lowY;y<=hiY;y++)for(let x=lowX;x<=hiX;x++){
    const u=((x-a.x)*cy-(y-a.y)*cx)/area,v=((y-a.y)*bx-(x-a.x)*by)/area;
    if(u<0||v<0||u+v>1)continue;
    const p=y*width+x,d=a.z+u*(b.z-a.z)+v*(c.z-a.z);
    if(d>z[p])continue;
    z[p]=d;const j=p*4;rgba.data[j]=color.r*f;rgba.data[j+1]=color.g*f;rgba.data[j+2]=color.b*f;rgba.data[j+3]=255;
   }
  }
 });
 ctx.putImageData(rgba,0,0);
}
