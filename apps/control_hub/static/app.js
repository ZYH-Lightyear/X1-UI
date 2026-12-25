const $=s=>document.querySelector(s), all=s=>Array.from(document.querySelectorAll(s));
const modelLabel=$('#modelLabel');
modelLabel.selectedIndex=localStorage.getItem('x1ModelLabel')==='GPT6.3 Astra'?1:0;
modelLabel.onchange=()=>localStorage.setItem('x1ModelLabel',modelLabel.value);
const paths={
 plug:'M14 4l6 6m-3-3 4-4M4 14l6 6m-3-3-4 4M7 11l6 6-2 2a4 4 0 0 1-6-6zM13 11l-3 3m6 0-3 3M17 3l4 4-3 5-6-6z',
 stop:'M5 5h14v14H5z',
 lock:'M5 10h14v11H5zM8 10V7a4 4 0 1 1 8 0v3',
 move:'M12 2v20M2 12h20M9 5l3-3 3 3M9 19l3 3 3-3M5 9l-3 3 3 3M19 9l3 3-3 3',
 rotate:'M20 11a8 8 0 1 0-2 7M20 5v6h-6M12 9v3l2 2',
 world:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M2 12h20M12 2a16 16 0 0 0 0 20 16 16 0 0 0 0-20',
 arm:'M3 21h11M5 20l2-6m4 6 1-7M8 10l-2-5 3-2 8 3 1 4-8-1M7 13a2 2 0 1 0 4 0 2 2 0 1 0-4 0M17 10v2l-3 2 2 3m1-5 4 2-1 3',
 grip:'M10 3h4v4h-4zM12 7v3M4 10h16M5 10v7l4 4m10-11v7l-4 4',
 open:'M4 4H2v16h2M20 4h2v16h-2M11 12H6l3-3m-3 3 3 3m4-3h5l-3-3m3 3-3 3',
 close:'M5 4H3v16h2M19 4h2v16h-2M5 12h5L7 9m3 3-3 3m12-3h-5l3-3m-3 3 3 3',
 activity:'M2 12h5l3-8 4 16 3-8h5',
 prompt:'M4 5l7 7-7 7M13 19h8',
 reset:'M3 5v6h6M3 11a9 9 0 1 1 2 7',
 camera:'M3 6h12v12H3zM15 10l6-3v10l-6-3',
 cube:'M12 2 2.8 7v10l9.2 5 9.2-5V7zM3 7l9 5 9-5m-9 5v10',
 expand:'M9 4H4v5M15 4h5v5M4 15v5h5m6 0h5v-5',
 shrink:'M4 9h5V4m6 0v5h5M9 20v-5H4m16 0h-5v5',
 arrow:'M4 12h16m-7-7 7 7-7 7',
 turn:'M4 12a8 8 0 1 1 3 6M4 6v6h6'
};
const svg=(name,transform='')=>'<svg aria-hidden="true" viewBox="0 0 24 24" style="transform:'+transform+'"><path d="'+paths[name]+'" '+(name==='stop'?'fill="currentColor"':'')+'/></svg>';
all('[data-icon]').forEach(el=>el.outerHTML=svg(el.dataset.icon));
const feeds=$('#feeds'), names=['Head camera','Robot view','Left wrist','Right wrist'];
for(const [idx,id] of ['ego','robot','left','right'].entries()){
 const twin=id==='robot', label=names[idx];
 const content=twin?'<div class="viewport" aria-label="X1 joint view"></div><canvas class="gizmo" width="120" height="112"></canvas><span class="modelhint">Drag to orbit</span>':'<img alt="'+label+'">';
 feeds.insertAdjacentHTML('beforeend','<div class="feed" id="view-'+id+'">'+content+
 '<div class="feedbar"><div class="tag">'+svg(twin?'cube':'camera')+label+'</div><div class="spacer"></div>'+
 (twin?'<button id="viewReset" class="smallbtn" aria-label="Reset 3D view" title="Reset 3D view">'+svg('reset')+'</button>':'')+
 '<button class="smallbtn expand" data-label="'+label+'" aria-label="Expand '+label+'">'+svg('expand')+'</button></div></div>');
}
function enlarge(el){
 const old=$('.expanded'),on=old!==el;
 if(old){old.classList.remove('expanded');const b=old.querySelector('.expand');b.innerHTML=svg('expand');b.ariaLabel='Expand '+b.dataset.label}
 feeds.classList.toggle('large',on);
 if(on){el.classList.add('expanded');const b=el.querySelector('.expand');b.innerHTML=svg('shrink');b.ariaLabel='Restore '+b.dataset.label}
}
all('.expand').forEach(b=>b.onclick=()=>enlarge(b.closest('.feed')));
all('.feed img').forEach(img=>img.ondblclick=()=>enlarge(img.parentNode));
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&$('.expanded'))enlarge($('.expanded'))});
for(const rot of [false,true]){
 for(const [i,axis] of ['x','y','z'].entries()){
  for(const dir of [-1,1]){
   const op=rot?['roll','pitch','yaw'][i]:axis;
   const name=rot?['Roll','Pitch','Yaw'][i]:[['Back','Forward'],['Right','Left'],['Down','Up']][i][+(dir>0)];
   const s=(dir>0?'+':'−')+axis.toUpperCase();
   const arrow=rot?svg('turn','scaleX('+(-dir)+')'):svg('arrow','rotate('+((dir>0?0:180)+[-45,180,-90][i])+'deg)');
   $(rot?'#rotate':'#move').insertAdjacentHTML('beforeend','<button class="'+axis+'" data-axis="'+op+'" data-dir="'+dir+'" id="'+op+(dir<0?'-minus':'-plus')+'" aria-label="'+s+' '+name+'">'+arrow+'<b>'+s+'</b><span>'+name+'</span></button>');
  }
 }
}
let frame='world',monitoring=false, demo, sample, arm='left', degree=5, key, session=sessionStorage.getItem('skydiveSession');
let busy=false, ready=false, pending=false, generation=0, previewTargets, model, lastLive=0;
const live=()=>!!session;
const label=s=>s[0].toUpperCase()+s.slice(1);
function say(s,bad=false){
 const el=$('#message');el.textContent=el.title=s;el.style.color=bad?'#ffac9e':'';
}
function worldAngles(q){
 const [x,y,z,w]=q;
 return [Math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),Math.asin(Math.max(-1,Math.min(1,2*(w*y-z*x)))),Math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))].map(a=>a*180/Math.PI);
}
// Assign both sets of values from the same pose without rebuilding the table on every poll.
const poseCells=['Left','Right'].map(side=>{
 const row=$('#readouts tbody').insertRow();
 row.innerHTML='<th scope="row"><strong><i class="lamp"></i>'+side+' arm</strong></th>';
 return all('#readouts thead th').slice(1).map(heading=>{
  const cell=row.insertCell();
  cell.className=heading.className;
  cell.dataset.label=heading.textContent.trim();
  return cell;
 });
});
function readouts(){
 if(!sample)return;
 const arms=live()||monitoring?sample.arms:previewTargets;
 arms.forEach(({pose,jaw},i)=>{
  const xyz=pose.slice(0,3).map(x=>x*1000);
  const angles=worldAngles(pose.slice(3));
  [...xyz,...angles,jaw].forEach((v,j)=>{
   const cell=poseCells[i][j], text=v.toFixed(1);
   if(cell.textContent!==text)cell.textContent=text;
  });
 });
 const jaw=arms[+(arm==='right')].jaw;
 $('#jaw').textContent=jaw.toFixed(1)+'%';$('#opening div').style.width=Math.max(0,Math.min(100,jaw))+'%';
}
const cameraNames=['ego','left','right'];
function drawVideo(frames,ages=null){
 for(const id of cameraNames){
  const tile=$('#view-'+id),img=tile.querySelector('img');
  if(frames[id]&&img.getAttribute('src')!==frames[id])img.src=frames[id];
  const note=ages===null?'':ages[id]==null?'Camera offline':ages[id]>1?'Delayed · '+ages[id].toFixed(1)+' s':'';
  tile.dataset.warning=note;
 }
}
function clearVideo(){
 for(const id of cameraNames)$('#view-'+id+' img').removeAttribute('src');
 drawVideo({},{});
}
async function videoLoop(gen){
 if(gen!==generation||!session)return;
 try{
  const {frames,ages}=await api('cameras',null,1400);
  if(gen!==generation||!session)return;
  drawVideo(frames,ages);
 }catch{
  if(gen!==generation||!session)return;
  drawVideo({},{});
 }
 setTimeout(()=>videoLoop(gen),600);
}
function startLive(){
 const gen=++generation;
 clearVideo();
 return poll(gen).finally(()=>videoLoop(gen));
}
function show(data){
 sample=data;
 if(data.frames)drawVideo(data.frames,data.ages);
 readouts();
 model?.update(data.joints,arm);
}
function connectionLabel(){
 if(pending)return 'Connecting…';
 if(!live())return monitoring?'Monitor':'Preview';
 // A pending HTTP request and an old busy sample are not evidence of motion.
 if(feedError==='Offline')return 'Offline';
 if(feedError||(lastLive&&performance.now()-lastLive>1300))return 'Delayed';
 if(!lastLive)return 'Checking…';
 if(sample?.arms.some(a=>a.running))return 'Moving';
 if(busy||sample?.busy)return 'Pending';
 return ready?'Live':'Not ready';
}
function renderMode(){
 const actual=live();
 document.body.classList.toggle('live',actual||monitoring);
 const mode=connectionLabel();
 document.body.classList.toggle('stale',mode==='Offline'||mode==='Delayed'||mode==='Not ready');
 $('#mode span').textContent=mode;
 $('#mode').title=actual||monitoring?'KSystem · '+(sample?.machine_id||demo?.machine_id||'X1'):'Recorded views. Steps only preview the target.';
 $('#connect span').textContent=actual?'Disconnect':'Connect X1';
 $('#connect').disabled=busy||pending;
 $('#stop').disabled=!actual||!(busy||sample?.busy);
 $('#reset').hidden=actual;
 all('[data-axis]').forEach(b=>b.disabled=!demo||pending||busy||monitoring||(actual&&!ready));
 all('[data-arm],[data-frame]').forEach(b=>b.disabled=busy);
}
function reset(){
 monitoring=false;
 $('#reset').innerHTML=svg('reset')+'Reset preview';
 previewTargets=structuredClone(demo.arms);
 show(demo);$('#source').textContent='Preview · '+(demo?.model_name||'X1');renderMode();
 say('Preview mode · No commands sent to X1');
}
$('#reset').onclick=()=>{generation++;reset()};
async function watch(gen){
 if(gen!==generation||session||pending)return;
 try{
  const data=await api('monitor',null,2600);
  if(gen!==generation||session||pending)return;
  if(!monitoring){
   monitoring=true;
   $('#reset').innerHTML=svg('reset')+'Try preview';
   clearVideo();say('Read-only · Another tab is connected to X1');
  }
  show(data);
  $('#source').textContent='Joints · '+data.age.toFixed(1)+' s ago';
  lastLive=performance.now();renderMode();
 }catch(e){
  if(gen!==generation||session||pending)return;
  if(monitoring){reset();say('Live feed lost · Preview only',true)}
  else if(!sample)reset();
  return;
 }
 setTimeout(()=>watch(gen),200);
}
for(const group of ['arm','angle']){
 all('[data-'+group+']').forEach(b=>b.onclick=()=>{
  all('[data-'+group+']').forEach(a=>a.setAttribute('aria-pressed',String(a===b)));
  if(group==='arm'){arm=b.dataset.arm;document.body.dataset.arm=arm;readouts();if(sample)model?.update(sample.joints,arm)}
  else degree=Number(b.dataset.angle);
 })
}
const step=$('#step');
step.oninput=()=>{
 $('#stepTxt').textContent=step.value+' mm';
 step.style.setProperty('--pct',(step.value-1)*100/99+'%');
};
all('[data-frame]').forEach(b=>b.onclick=()=>{
 frame=b.dataset.frame;
 all('[data-frame]').forEach(t=>t.setAttribute('aria-pressed',String(b===t)));
 $('#axes').textContent=label(frame)+' axes';
 $('#move').classList.toggle('local',frame==='local');
 all('#move button').forEach(t=>{
  const text=t.querySelector('span');
  t.dataset.world??=text.textContent;
  text.textContent=frame==='local'?'Local':t.dataset.world;
  t.ariaLabel=t.querySelector('b').textContent+' '+text.textContent;
 });
});
function mul([x,y,z,w],[i,j,k,l]){
 return [w*i+x*l+y*k-z*j,w*j+y*l+z*i-x*k,w*k+z*l+x*j-y*i,w*l-x*i-y*j-z*k]
}
function simulate(axis,value){
 const a=previewTargets[+(arm==='right')];
 if(axis==='grip')a.jaw=value>0?100:0;
 else if(axis.length===1){
  let v=[0,0,0,0];v['xyz'.indexOf(axis)]=value/1000;
  const [x,y,z,w]=a.pose.slice(3);
  if(frame==='local')v=mul(mul(a.pose.slice(3),v),[-x,-y,-z,w]);
  for(let j=0;j<3;j++)a.pose[j]+=v[j];
 }
 else {
  const t=value*Math.PI/360,q=[0,0,0,Math.cos(t)];
  q[['roll','pitch','yaw'].indexOf(axis)]=Math.sin(t);
  const old=a.pose.slice(3);
  a.pose.splice(3,4,...(frame==='local'?mul(old,q):mul(q,old)));
 }
 $('#source').textContent='Preview targets · Recorded views';readouts();
}
async function api(path,body,timeout=5000){
 const req={headers:{'X-Key':key||'','X-Session':session||(path==='connect'?localStorage.getItem('skydiveOwner'):'')||''},signal:AbortSignal.timeout(timeout)};
 if(body){req.method='POST';req.headers['Content-Type']='application/json';req.body=JSON.stringify(body)}
 const res=await fetch('/'+path,req), data=await res.json();
 if(!res.ok)throw Error(data.error||'Request failed');
 return data;
}
document.body.dataset.arm=arm;
let feedError='',lastStepError="";
async function poll(gen){
 if(gen!==generation||!session)return;
 try{
  const data=await api('state',null,2200);
  if(gen!==generation)return;
  lastLive=performance.now();ready=data.ready;
  if(feedError){feedError='';say('Live feedback restored')}
  show(data);$('#source').textContent='Joints · '+data.age.toFixed(1)+' s ago';
  // The header reflects availability. Keep the last command receipt intact.
 }catch(e){
  if(gen!==generation)return;
  ready=false;feedError=e.message==='Controller connection changed'?'Offline':'Delayed';
  $('#source').textContent=feedError==='Offline'?'Joints offline':'Joints delayed';
  const offline=e.message==='Controller connection changed'?'Control link lost · Disconnect, then Connect X1':e.message;
  say(lastStepError?lastStepError+' · '+offline:offline,true);
  if(e.message==='Reconnect to X1'){session=null;sessionStorage.removeItem('skydiveSession');reset();return}
 }
 renderMode();
 if(sample?.busy)$('#stop').disabled=false;
 setTimeout(()=>poll(gen),155);
}
setInterval(()=>{
 if(!pending&&(session||monitoring)&&lastLive&&performance.now()-lastLive>1300){
  ready=false;$('#source').textContent=feedError==='Offline'?'Joints offline':'Joints delayed';if(monitoring){generation++;reset();say('Live feed lost · Preview only',true)}renderMode()
 }
},350);
$('#connect').onclick=async()=>{
 pending=true;ready=false;generation++;renderMode();
 try{
  if(session){
   await api('disconnect',{},18000);session=null;localStorage.removeItem('skydiveOwner');sessionStorage.removeItem('skydiveSession');reset();
  }else{
   clearVideo();say('Connecting to X1 · Waiting for KSystem');
   const data=await api('connect',{},52000);
   monitoring=false;lastStepError='';feedError='';session=data.session;localStorage.setItem('skydiveOwner',session);sessionStorage.setItem('skydiveSession',session);lastLive=0;
   say('Connected to X1 · One click sends one step');
   $('#source').textContent='Waiting for feedback';await startLive();
  }
 }catch(e){if(!session)reset();say((session?'Disconnect failed · ':'Preview · ')+e.message,true);if(session)startLive()}
 finally{pending=false;renderMode()}
};
$('#stop').onclick=async()=>{
 try{say((await api('stop',{},8000)).message)}catch(e){say(e.message,true)}
};
all('[data-axis]').forEach(b=>b.onclick=async()=>{
 const axis=b.dataset.axis,dir=Number(b.dataset.dir);
 const amount=dir*(axis==='grip'?1:axis.length===1?+step.value:degree);
 const desc=label(arm)+' · '+(axis==='grip'?'':label(frame)+' ')+(axis==='grip'?(dir>0?'Open grip':'Close grip'):(dir>0?'+':'−')+(axis.length===1?axis.toUpperCase():label(axis))+' '+Math.abs(amount)+(axis.length===1?' mm':'°'));
 if(monitoring)return;
 if(!session){generation++;simulate(axis,amount);say(desc+' · Preview only');return}
 if(busy||!ready||pending||performance.now()-lastLive>1300)return;
 lastStepError='';busy=true;renderMode();say(desc+' · Pending');
 try{
  const result=await api('step',{arm,axis,amount,frame},100000);
  say(desc+' · '+result.message.replaceAll('_',' '),!result.ok);
 }catch(e){lastStepError=desc+' · '+e.message;say(lastStepError,true)}
 finally{busy=false;ready=false;renderMode()}
});
renderMode();
demo=await api('preview');key=demo.key;
if(session){previewTargets=structuredClone(demo.arms);say('Checking X1 connection');startLive()}else {reset();watch(++generation)}
import('./model.js').then(async lib=>{
 model=await lib.init($('.viewport'),$('.gizmo'));
 $('#viewReset').onclick=model.reset;
 if(sample)model.update(sample.joints,arm)
}).catch(e=>{console.warn(e);$('.modelhint').textContent='3D view unavailable';$('#viewReset').disabled=true});

import('./video.js').then(({install})=>install(()=>{if(sample)model?.update(sample.joints,arm)},key));
