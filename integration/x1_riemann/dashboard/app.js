'use strict'
const $=s=>document.querySelector(s), video=$('video'), slider=$('input'), dialog=$('dialog')
const text=(s,t)=>$(s).textContent=t, show=(s,b)=>$(s).hidden=!b
const sec=n=>Number.isFinite(n)?n.toFixed(2):'—'
const clock=n=>[Math.floor(n/60),Math.floor(n%60)].map(v=>String(v).padStart(2,'0')).join(':')
const stamp=n=>new Date(n*1000).toLocaleString('sv-SE',{hour12:false})
const html=t=>String(t??'').replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';')
const pretty=obj=>JSON.stringify(obj,(k,v)=>typeof v==='number'?+v.toFixed(5):v,2)
const vector=v=>v.map(n=>n.toFixed(4)).join(', ')
const fetchJSON=async url=>{const r=await fetch(url);if(!r.ok) throw Error(r.status);return r.json()}
let id=new URLSearchParams(location.search).get('run'), auto=!id, runs=[],meta={},steps=[],sel=-1,follow=true
let snapshot=false, base='', origin=0, version='', updating=false, loaded=''
const media=()=>meta.video?.status==='saved'
const recording=()=>meta.video?.status==='recording' && meta.active
const offset=s=>Math.max(0,s.start-origin)
function status(s){
 const r=s.result, receipt=r?.receipt?.result
 if(s.inference_error || r?.tool_error) return '出错'
 if(r?.cell)return r.cell.stopped?'未下发':r.cell.error?'出错':'已运行'
 if(s.finish) return ({done:'报告完成',stuck:'受阻',keep_partial:'部分完成'})[s.finish.status]||s.finish.status
 if(!s.tool) return s.inference?'未调工具':meta.active?'推理中':'未完成'
 if(!r) return meta.stopped?.includes('before dispatch')?'未下发':meta.active?'等待回执':'无回执'
 if(r.rejected) return '拒绝'
 if(receipt) return receipt.status!==0?'异常':r.reached===false?'未到位':'已回执'
 return r.request?'仅预览':s.tool==='measure'?'已测量':'已观测'
}
function result(s){
 const r=s.result, native=r?.receipt?.result, move=r?.request?.XquatMoveReq
 if(s.finish) return s.finish.summary||s.finish.status
 if(!r) return s.inference_error||status(s)
 if(r.cell){
   const calls=r.cell.calls.map(c=>'robot.'+c.name+'('+c.args+')').join('\n')
   const intent=r.cell.stopped&&meta.preview?.intent
   const xyz=meta.preview?.request?.XquatMoveReq?.target_xyz
   return [calls,r.cell.output,intent?'X1 预览 · 未下发':r.cell.error,intent&&xyz?'arm_base_link  ['+vector(xyz)+'] m':null].filter(Boolean).join('\n')
 }
 if(r.tool_error||r.rejected) return r.tool_error||r.rejected
 const lines=[]
 if(r.surface_xyz_m) lines.push('世界坐标  ['+vector(r.surface_xyz_m)+'] m','像素  ('+r.pixel.map(v=>+v.toFixed(2)).join(', ')+')'+(r.rgb?'    RGB  '+r.rgb.join(' / '):''))
 if(r.head_crop_xyxy) lines.push('头摄裁剪  ['+r.head_crop_xyxy.join(', ')+'] px')
 if(r.request) lines.push(native?'KSystem  '+native.stage+' · '+(native.terminal_reason||native.code):'预览生成，未下发')
 if(native?.timing){
  const t=native.timing
  lines.push('控制器总计 '+sec(t.total_ms/1000)+' s   ·   规划 '+sec(t.planning_ms/1000)+' s   ·   执行 '+sec(t.execution_ms/1000)+' s')
 }
 if(move) lines.push('arm_base_link  ['+vector(move.target_xyz)+'] m')
 if(r.at) lines.push('实测世界坐标  ['+vector(r.at)+'] m')
 if(r.holding!=null && r.opening!=null) lines.push('夹爪开度  '+(r.opening*100).toFixed(1)+'%   ·   '+(r.holding?'已夹持':'未夹持'))
 return lines.join('\n')||pretty(r)
}
function metrics(){
 const s=steps[sel]||{}, m=s.inference||{}
 const running=meta.active && !s.inference && !s.inference_error && s.start && !s.tool
 const stats=[
 ['推理耗时',sec(running?Date.now()/1000-s.start:m.seconds),'s'],
 ['输出速度',sec(m.output_tps),'tok/s'],
 meta.protocol?.startsWith('Official')?['生成模式','非流式','']:['首段响应',sec(s.first_delta_s??m.first_delta_s),'s'],
 ['输出 / 输入 Token',m.output_tokens!=null?m.output_tokens+' / '+m.input_tokens:'—','']]
 $('#metrics').innerHTML=stats.map(([label,value,unit])=>'<div><span>'+label+'</span><b>'+html(value)+'</b><small>'+unit+'</small></div>').join('')
}
function focusStep(n,seek=false){
 const change=sel!==n
 sel=n
 const s=steps[n], m=s?.inference
 $('#prev').disabled=n<=0
 $('#next').disabled=n>=steps.length-1
 for(const [i,b] of Array.from($('#rows').children).entries()) b.classList.toggle('chosen',i===n)
 if(change && n>=0){
   const row=$('#rows').children[n], box=$('#rows')
   if(row&&row.offsetTop+row.offsetHeight>box.scrollTop+box.clientHeight) box.scrollTop=row.offsetTop+row.offsetHeight-box.clientHeight
   else if(row&&row.offsetTop<box.scrollTop) box.scrollTop=row.offsetTop
   $('details').open=false
 }
 metrics()
 text('#turn',s?'#'+String(n+1).padStart(2,'0')+' / '+steps.length:'—')
 text('#source',m?'vLLM · '+(m.reasoning_tokens??'—')+' tokens':s?.text?'vLLM · streaming':'')
 text('#thought',m?.reasoning||s?.text||(!s&&meta.active?'正在获取观测…':!m&&meta.active&&!s?.tool?'等待推理输出…':m?'此轮服务未返回 reasoning 字段。':'历史任务未采集推理内容。'))
 if(change) $('#thought').scrollTop=0
 if(s?.text&&follow) $('#thought').scrollTop=$('#thought').scrollHeight
 text('#tool',s?.tool||'')
 text('#action',s?.tool==='python'&&s.arguments?.code?s.arguments.code:s?.tool?s.tool+'('+JSON.stringify(s.arguments,null,2)+')':meta.active?'等待工具调用':'未生成工具调用')
 text('#latency',s?.returned?'调用至回执 '+((s.returned-s.call)<.1?Math.round(1000*(s.returned-s.call))+' ms':sec(s.returned-s.call)+' s'):'')
 text('#result',s?result(s):'—')
 text('#raw',s?JSON.stringify({state:s.state,model_feedback:s.model_feedback,result:s.result,preview:s.result?.cell?.stopped?meta.preview:undefined,content:m?.content},null,2):'—')
 if(seek && s && media()){video.pause();video.currentTime=offset(s)}
 const inputs=s?.inputs||[]
 show('#inputs',inputs.length)
 $('#inputs').innerHTML=inputs.length?'模型输入'+inputs.map((k,i)=>'<a target="_blank" rel="noopener" href="'+base+'input-'+s.turn+'/'+html(k)+'.jpg">'+(meta.verified?(['头摄','左腕','右腕'][i]||'观察 '+(i-2)):['头摄网格','左腕','右腕','局部放大'][i])+' ↗</a>').join(''):''
 if(snapshot || (!media()&&!recording())) frames()
}
function choose(n){
 if(n<0||n>=steps.length)return
 follow=false;focusStep(n,true)
}
function render(){
 const v=meta.video
 origin=v.start||meta.time
 const on=meta.active
 text('#kind',meta.live?'真机任务':'只读预览')
 $('#kind').classList.toggle('physical',!!meta.live)
 text('#stat',on?'运行中':meta.error?'异常结束':meta.stopped?'已中止':meta.preview?'预览结束':meta.finish?'已结束':'历史记录')
 $('#stat').style.color=meta.error||meta.stopped?'#ffbe7d':'#69e1bf'
 text('#date',stamp(meta.time))
 const profile=meta.prompt_variant==='x1'?'X1 Variant':'RoboDojo'
 text('#model',(meta.model||'X1')+(meta.protocol?.startsWith('Official')?' · 官方 Agent / '+profile:' · 旧版适配'))
 text('#task',meta.task)
 show('#prompt',!!meta.verified);$('#prompt').href=base+'official-prompt.md'
 $('#log').href=base+'events.jsonl'; $('#log').download=id+'.jsonl'
 $('#save').href=base+'cameras.mp4'; $('#save').download=id+'.mp4'
 show('#save',media())
 const warning=[meta.error||meta.stopped||meta.warning,v.status==='failed'?'录制失败 · '+v.error:recording()&&v.error?v.error:null].filter(Boolean).join(' · ')
 text('#notice',warning);show('#notice',!!warning)
 text('#foot',id+'   /   '+clock((meta.last||meta.time)-meta.time))
 text('#quality',v.fps?v.fps+' fps  ·  '+v.frames+' 帧  ·  '+v.missing+' 帧缺失':steps.some(s=>s.snapshot)?'仅观测快照':'仅日志')
 const timed=steps.filter(s=>s.inference?.seconds)
 const sum=timed.reduce((total,s)=>total+s.inference.seconds,0)
 text('#count',steps.length+' 轮'+(sum?'  ·  推理共 '+sec(sum)+' s':''))
 show('#follow',on||!auto)
 text('#follow',auto&&follow?'跟随中':'跟随最新')
 const max=Math.max(.1,...steps.map(s=>s.inference?.seconds||0))
 $('#rows').innerHTML=steps.map((s,i)=>{
   const m=s.inference, tag=status(s), style=/异常|未下发|出错|未到位|拒绝/.test(tag)?'#ffb18e':'#bcd6cf'
   return '<button class="row"><span>'+String(i+1).padStart(2,'0')+'</span><span>'+clock(offset(s))+'</span><b class="'+html(s.tool)+'">'+html(s.result?.cell?.calls?.at(-1)?.name||s.tool||'…')+'</b><em>'+sec(m?.seconds)+(m?'s<u style="--w:'+(100*m.seconds/max)+'%"></u>':'')+'</em><span>'+sec(m?.output_tps)+'</span><span style="color:'+style+'">'+html(tag)+'</span></button>'
 }).join('')||'<div class="empty">'+(on?'正在获取观测…':'没有工具记录')+'</div>'
 if(media() && loaded!==id){
   loaded=id;video.src=base+'cameras.mp4';video.poster=base+'latest.jpg'
   slider.max=v.duration
   $('#marks').innerHTML=steps.map(s=>'<i style="left:'+Math.min(100,offset(s)/v.duration*100)+'%"></i>').join('')
 }
 if(!on && sel<0 && steps.length) sel=0
 if(media() && follow && sel>0 && video.currentTime===0 && version)video.currentTime=offset(steps[sel])
 const index=on&&follow?steps.length-1:Math.min(Math.max(0,sel),steps.length-1)
 focusStep(index)
 frames()
}
function frames(){
 const v=meta.video, step=steps[sel]
 const movie=media()&&!snapshot, cam=recording()&&!snapshot
 show('video',movie);show('#live',cam)
 show('#stills',!movie&&!cam&&!!step?.snapshot)
 show('.labels',movie||cam||!!step?.snapshot)
 show('#snap',(media()||recording())&&!!step?.snapshot)
 text('#snap',snapshot?'返回'+(media()?'录像':'实时'):'观测快照')
 if(cam) $('#live').src=base+'latest.jpg?t='+v.frames
 show('#absent',!movie&&!cam&&!step?.snapshot)
 if(!movie&&!cam&&step?.snapshot){
   document.querySelectorAll('#stills img').forEach((img,i)=>{
     const src=base+step.sequence+'/'+['head','left_wrist','right_wrist'][i]+'.png'
     if(img.getAttribute('src')!==src) img.src=src
   })
 }
 show('#play',movie);show('input',movie);show('#marks',movie)
 text('#pos',movie?clock(video.currentTime):cam?'● 录制中':step?.snapshot?'观测快照  #'+step.sequence:meta.active?'等待观测':'仅日志')
 text('#length',movie?clock(v.duration):cam?clock(v.frames/v.fps):'')
}
function progress(){
 if(!media()||snapshot)return
 text('#pos',clock(video.currentTime));slider.value=video.currentTime
 slider.style.setProperty('--v',100*video.currentTime/meta.video.duration+'%')
 const n=steps.findLastIndex(s=>offset(s)<=video.currentTime+.02)
 if(steps.length && Math.max(n,0)!==sel)focusStep(Math.max(n,0))
}
slider.oninput=()=>{video.currentTime=+slider.value;progress()}
video.ontimeupdate=progress
video.onplay=()=>text('#play','Ⅱ')
video.onpause=()=>text('#play','▶')
text('#play','▶')
$('#play').onclick=()=>video.paused?video.play():video.pause()
video.onclick=$('#play').onclick
$('#snap').onclick=()=>{video.pause();snapshot=!snapshot;frames()}
$('#full').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('.media').requestFullscreen()
$('#prev').onclick=()=>choose(sel-1)
$('#next').onclick=()=>choose(sel+1)
$('#rows').onclick=e=>{const b=e.target.closest('button');if(b) choose([...$('#rows').children].indexOf(b))}
function openRun(run,latest){
 id=run;follow=true;auto=latest;sel=-1;snapshot=false;version=''
 video.pause();video.removeAttribute('src');video.load();loaded='';slider.value=0;slider.style.setProperty('--v','0%')
 history.replaceState(null,'',latest?'/':'/?run='+run)
 poll()
}
$('#follow').onclick=()=>openRun(runs[0].id,true)
$('#history').onclick=()=>{
 $('#all').replaceChildren()
 for(const r of runs){
  const b=document.createElement('button'), small=document.createElement('small')
  small.textContent=stamp(r.time)+'   /   '+(r.live?'真机任务':'只读预览')
  b.append(small,r.task);b.classList.toggle('chosen',id===r.id)
  b.onclick=()=>{dialog.close();openRun(r.id,false)}
  $('#all').append(b)
 }
 dialog.showModal()
}
$('#close').onclick=()=>dialog.close()
async function poll(){
 if(updating)return
 updating=true
 try{
  runs=await fetchJSON('/api/runs')
  if(!runs.length){text('#task','暂无任务');return}
  if(!runs.some(r=>r.id===id)||auto&&id!==runs[0].id){
    id=runs[0].id;follow=true;sel=-1;snapshot=false;version='';video.pause();slider.value=0;slider.style.setProperty('--v','0%')
  }
  const cur=id
  if(!version||meta.active||meta.video?.status==='recording'||meta.video?.status==='starting'){
   const data=await fetchJSON('/api/run/'+cur)
   if(cur!==id)return
   meta=data.meta;steps=data.steps;base='/media/'+cur+'/'
   const key=cur+':'+[meta.last,meta.active,meta.video.status,meta.video.error].join('/')
   if(key!==version){render();version=key}
   else if(meta.active){metrics();frames()}
  }
  text('#connection','本地监看');$('#connection').className='ok'
 }catch(e){text('#connection','读取失败');$('#connection').className='';console.error(e)}
 finally{updating=false}
}
poll();setInterval(poll,750)
