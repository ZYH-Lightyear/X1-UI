import * as T from 'three';
import {OrbitControls} from '/orbit.js';
const $=id=>document.getElementById(id);
const json=async path=>(await fetch(path)).json();
const bin=async path=>(await fetch(path)).arrayBuffer();
const area=$('viewport'), world=new T.Scene(), camera=new T.PerspectiveCamera(36,1,.005,40);
camera.up.set(0,0,1);
const def=await json('/scene'), stride=def.geoms.length*7+8;
let renderer,orbit,meshes=[],track,values,len=0,frame=0,playing=false,origin,offset=0,seq=0,version,shot;
const presets={full:[[-1.03,-2.83,1.94],[.41,0,.68]],top:[[.42,-.001,3.55],[.42,0,.67]],near:[[.79,.45,1.12],[.24,.19,.86]]};
const redraw=()=>renderer?.render(world,camera);
function view(key){
  camera.position.fromArray(presets[key][0]);orbit.target.fromArray(presets[key][1]);orbit.update();
  document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('on',b.dataset.view===key));redraw();
}
async function setup(){
  renderer=new T.WebGLRenderer({antialias:true,alpha:true});renderer.setPixelRatio(Math.min(2,devicePixelRatio));
  area.append(renderer.domElement);orbit=new OrbitControls(camera,renderer.domElement);
  orbit.maxPolarAngle=Math.PI*.49;orbit.minDistance=.1;orbit.maxDistance=10;
  orbit.addEventListener('change',redraw);
  new ResizeObserver(()=>{camera.aspect=area.clientWidth/area.clientHeight;camera.updateProjectionMatrix();renderer.setSize(area.clientWidth,area.clientHeight);redraw()}).observe(area);
  world.add(new T.HemisphereLight(0xe4f2ff,0x8ca0bb,1.65));
  const sun=new T.DirectionalLight(0xfff6e7,2.25);sun.position.set(2,-2,5);world.add(sun);
  const rim=new T.DirectionalLight(0x99caff,1.25);rim.position.set(-2,2,1);world.add(rim);
  const grid=new T.GridHelper(9,90,0x567898,0x435974);grid.rotateX(Math.PI/2);
  grid.material.transparent=true;grid.material.opacity=.40;world.add(grid);
  const buf=await bin('/meshes'), cache=[];
  def.geoms.forEach(({name,mesh:i,size,rgb})=>{
    if(i>=0&&!cache[i]){
      const geom=new T.BufferGeometry();
      const pos=new Float32Array(buf,def.verts[i]*12,3*((def.verts[i+1]??def.nverts)-def.verts[i]));
      const idx=new Uint32Array(buf,(def.nverts+def.faces[i])*12,3*((def.faces[i+1]??def.nfaces)-def.faces[i]));
      geom.setAttribute('position',new T.BufferAttribute(pos,3));geom.setIndex(new T.BufferAttribute(idx,1));geom.computeVertexNormals();cache[i]=geom;
    }
    let color=new T.Color(...rgb).convertSRGBToLinear();
    if(name==='red') color.set(0xf63134);if(name==='blue')color.set(0x1466fa);
    const mesh=new T.Mesh(i<0?new T.BoxGeometry(...size.map(n=>n*2)):cache[i],new T.MeshStandardMaterial({color,roughness:.68,metalness:i<0?0:.13}));
    world.add(mesh);meshes.push(mesh);
  });
  for(const btn of document.querySelectorAll('[data-view]'))btn.onclick=()=>view(btn.dataset.view);
  view('full');
}
let mode='raw';
function enlarge(src){
 const dialog=$('zoom');
 dialog.querySelector('img').src=src;
 dialog.showModal();
}
function showRequest(){
 const entry=track.inputs.find(e=>e.turn===Number($('turn').value));
 $('gallery').replaceChildren();
 if(!entry) return;
 for(const [i,key] of entry.images.entries()){
   const button=document.createElement('button'),img=new Image(),label=document.createElement('span');
   img.src='/run/'+track.id+'/input/'+key;
   img.alt='模型实收图 '+(i+1);
   img.onload=()=>label.textContent='#'+(i+1)+' · '+img.naturalWidth+'×'+img.naturalHeight;
   button.append(img,label);button.onclick=()=>enlarge(img.src);
   $('gallery').append(button);
 }
}
function images(){
 if(!track||!shot)return;
 const actual=mode==='input';
 $('cams').hidden=actual;$('requests').hidden=!actual;
 $('camNote').textContent=actual?(track.inputs.length?'按请求原序排列，包含历史图像':track.id.startsWith('sim-model')?'暂未收到请求图像':'本轮未调用模型。可选择 RUA 模型记录。'):
 mode==='packed'?'640 × 480 · 补边后，工具裁剪前':track.raw?'1280 × 720 · 仿真原图':'640 × 360 · 历史帧去补边';
 if(actual){
  const prev=$('turn').value;
  $('turn').hidden=!track.inputs.length;
  $('turn').replaceChildren(...track.inputs.map(e=>new Option('第 '+e.turn+' 轮 · '+e.images.length+' 张',e.turn)));
  $('turn').value=track.inputs.some(e=>String(e.turn)===prev)?prev:String(track.inputs.at(-1)?.turn);
  showRequest();return;
 }
 for(const img of document.querySelectorAll('.cam img')){
    const route=mode==='raw'&&img.id!=='detail'?'raw/':'';
    img.src='/run/'+track.id+'/'+shot+'/'+route+img.id;
 }
}
$('turn').onchange=showRequest;
for(const key of ['raw','packed','input']){
 $(key).onclick=()=>{
  $(mode).classList.remove('active');mode=key;$(mode).classList.add('active');images();
 };
}
for(const [id,label] of Object.entries({detail:'抓取特写',head:'头摄',left_wrist:'左腕',right_wrist:'右腕'})){
 const button=document.createElement('button');button.className='cam';
 button.innerHTML='<img alt="'+label+'" id="'+id+'"><span>'+label+'</span>';
 button.onclick=()=>enlarge($(id).src);
 $('cams').append(button);
}
function show(n,force=false){
 if(!len)return;
 n=Math.max(0,Math.min(len-1,Math.round(n)));
 if(n===frame&&!force)return;
 frame=n;const t=n/20,base=n*stride;
 meshes.forEach((obj,i)=>{const j=base+i*7;obj.position.fromArray(values,j);obj.quaternion.fromArray(values,j+3)});redraw();
 const state=values.subarray(base+stride-8,base+stride);
 $('tcp').innerHTML=['左臂','右臂'].map((name,i)=>'<tr><td>'+name+'</td>'+Array.from(state.slice(i*4,i*4+4),(v,k)=>'<td>'+v.toFixed(k===3?0:1)+(k===3?'%':'')+'</td>').join('')+'</tr>').join('');
 $('seek').value=n;$('seek').style.setProperty('--p',100*n/Math.max(1,len-1)+'%');
 $('clock').innerHTML=t.toFixed(2)+' <span>/ '+((len-1)/20).toFixed(2)+' s</span>';
 const c=track.actions.find(a=>t>=a.start&&t<(a.end??Infinity));
 $('action').textContent=c?((c.arm==='left'?'左臂':'右臂')+' · '+(c.op==='goto'?'goto  ['+c.xyz.map(x=>Math.round(x*1000)).join(', ')+'] mm':'夹爪 '+Math.round(c.opening*100)+'%')+(c.ok===false?' · 未执行':'')):(n===len-1?'末帧':'静置');
 const snap=(n===len-1?track.steps.at(-1):null)??track.steps.filter(s=>s.t<=t+.00001).at(-1)??track.steps[0];
 if(snap&&snap.name!==shot){
   shot=snap.name;$('stamp').textContent=shot==='initial'?'初始帧':'步骤 '+Number(shot.slice(5))+' · '+snap.t.toFixed(2)+' s';
   images();
   if(!renderer)area.querySelector('img').src='/run/'+track.id+'/'+shot+'/overview';
 }
}
function tick(now){
 if(!playing)return;
 show(offset+(now-origin)*.02*Number($('speed').value));
 if(frame>=len-1) play(false);else requestAnimationFrame(tick);
}
function play(active){
 if(active&&frame>=len-1)show(0);
 origin=performance.now();offset=frame;
 if(active&&!playing)requestAnimationFrame(tick);
 playing=active;
 $('play').innerHTML='<svg viewBox="0 0 24 24"><path d="'+(active?'M5 4h5v16H5zM14 4h5v16h-5z':'M6 3L21 12 6 21Z')+'"/></svg>';
 $('play').setAttribute('aria-label',active?'暂停':'播放');
}
function seek(n){play(false);show(n)}
$('seek').oninput=e=>seek(+e.target.value);
$('play').onclick=()=>play(!playing);
$('speed').onchange=()=>{offset=frame;origin=performance.now()};
$('prev').onclick=()=>seek(track.actions.map(a=>Math.round(a.start*20)).filter(n=>n<frame).at(-1)??0);
$('next').onclick=()=>seek(track.actions.map(a=>Math.round(a.start*20)).find(n=>n>frame)??len-1);
document.onkeydown=e=>{if(e.code==='Space'&&!$('zoom').open&&!['INPUT','SELECT','BUTTON'].includes(e.target.tagName)){e.preventDefault();play(!playing)}};
async function load(id,latest=false){
 const ticket=++seq;play(false);if(track?.id!==id)$('turn').replaceChildren();
 const url='/run/'+id+'/';
 const [data,buf]=await Promise.all([json(url+'timeline'),bin(url+'poses')]);
 if(ticket!==seq)return;
 values=new Float32Array(buf);len=values.length/stride;
 track=data;version=data.version;shot=null;$('runs').value=id;
 $('seek').max=len-1;
 $('state').textContent=!data.done?'跟随中':id.startsWith('sim-scene')?'初始场景':'回放';
 $('source').textContent='KSystem · 20 FPS · '+len+' 帧';
 $('title').textContent=data.task==='Stack the red block on the blue block.'?'将红色积木叠到蓝色积木上':data.task;
 $('title').title=data.task;
 $('status').textContent=data.stacked?'本轮堆叠成功 · 水平偏差 '+Math.hypot(...data.offset.slice(0,2)).toFixed(2)+' mm':'';
 $('markers').replaceChildren();
 for(const c of data.actions){
   const m=document.createElement('i');m.style.left=100*c.start*20/Math.max(1,len-1)+'%';$('markers').append(m);
 }
 show(latest?len-1:0,true);
}
let ids='';
$('follow').onchange=()=>{if($('follow').checked&&$('runs').options.length)load($('runs').options[0].value,true)};
async function poll(){
 const entries=(await json('/runs')).sort((a,b)=>b.id.slice(-22).localeCompare(a.id.slice(-22)));
 if(!entries.length){$('title').textContent='等待仿真记录';return}
 const keys=entries.map(r=>r.id+'/'+r.turns).join(',');
 const current=entries.find(e=>e.id===track?.id);
 if(keys!==ids){
   const previous=ids;ids=keys;
   const options=entries.map(e=>{
     const opt=new Option();opt.value=e.id;
     const [,mode,date,hms]=e.id.match(/^sim-(.+)-(\d{8})-(\d{6})-\d+$/);
     opt.textContent=({check:'本地脚本','h20-check':'H20 脚本',scene:'场景预览',model:'RUA 模型'})[mode]+(e.turns?' · '+e.turns+' 轮':'')+' · '+date.slice(4,6)+'/'+date.slice(6)+' '+hms.match(/../g).join(':');
     return opt;
   });
   $('runs').replaceChildren(...options);
   if(!previous||!current||($('follow').checked&&current.id!==entries[0].id)){
     const target=previous?entries[0]:entries.find(e=>!e.done)??entries.find(e=>e.raw&&e.id.startsWith('sim-h20-check'))??entries.find(e=>e.raw&&e.id.startsWith('sim-check'))??entries[0];
     return load(target.id,!!previous||!target.done);
   }
   $('runs').value=current.id;
 }
 if(current&&(version!==current.version||track.done!==current.done))await load(current.id,true);
}
$('runs').onchange=e=>{$('follow').checked=false;load(e.target.value)};
try{await setup()}catch(err){
 console.error(err);renderer=null;meshes=[];area.innerHTML='<img alt="MuJoCo 场景">';$('hint').textContent='WebGL 不可用 · 显示仿真快照';document.querySelector('.views').hidden=true;
}
async function loop(){try{await poll()}catch(err){$('status').textContent='读取实验记录失败，正在重试';console.error(err)}finally{setTimeout(loop,1600)}}
loop();
