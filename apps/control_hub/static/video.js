// Local-only recording. Never request extra frames from the robot.
async function paint(ctx,redraw){
 const w=innerWidth,h=innerHeight;
 redraw();
 await new Promise(resolve=>requestAnimationFrame(resolve));
 const copy=document.body.cloneNode(true);
 copy.querySelectorAll('script').forEach(s=>s.remove());
 const canvases=document.querySelectorAll('canvas');
 copy.querySelectorAll('canvas').forEach((c,i)=>{
   const img=new Image();
   img.className=c.className;
   img.src=canvases[i].toDataURL();
   c.replaceWith(img);
 });
 copy.querySelector('select').selectedIndex=document.querySelector('select').selectedIndex;
 copy.querySelector('select option:checked')?.setAttribute('selected','');
 copy.querySelector('input[type=range]').setAttribute('value',document.querySelector('input[type=range]').value);
 const css=Array.from(document.styleSheets,s=>Array.from(s.cssRules,r=>r.cssText).join('\n')).join('\n');
 const style=document.createElement('style');
 style.textContent=css+'\n.viewport img{width:100%;height:100%;background:transparent}.feed img.gizmo{width:60px;height:56px;background:transparent}body{transform:translate('+(-scrollX)+'px,'+(-scrollY)+'px)}';
 copy.prepend(style);
 const xml=new XMLSerializer().serializeToString(copy);
 const svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'"><foreignObject width="100%" height="100%">'+xml+'</foreignObject></svg>';
 const frame=new Image();
 frame.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(svg);
 await frame.decode();
 const {width,height}=ctx.canvas,scale=Math.min(width/w,height/h);
 ctx.fillStyle='#0d1015';
 ctx.fillRect(0,0,width,height);
 ctx.drawImage(frame,(width-w*scale)/2,(height-h*scale)/2,w*scale,h*scale);
}
export function install(redraw,key){
 const button=document.querySelector('#record'),label=button.querySelector('span');
 const notice=document.createElement('output');
 notice.className='video-notice';
 document.body.append(notice);
 let active=null,hide;
 function notify(message,error=false){
   clearTimeout(hide);
   notice.textContent=message;
   notice.classList.toggle('error',error);
   if(!error)hide=setTimeout(()=>notice.textContent='',7000);
 }
 async function post(endpoint,headers={},body=null){
   const response=await fetch('/record/'+endpoint,{method:'POST',headers:{'X-Key':key,...headers},
      body,signal:AbortSignal.timeout(10000)});
   const result=await response.json();
   if(!response.ok)throw Error(result.error||'Write failed');
   return result;
 }
 function reset(){
   active=null;
   button.disabled=false;
   button.setAttribute('aria-pressed','false');
   label.textContent='Record';
 }
 function stop(){
   button.disabled=true;
   label.textContent='Saving…';
   clearTimeout(active.timer);
   if(active.rec.state!=='inactive')active.rec.stop();
 }
 button.onclick=async()=>{
   if(active)return stop();
   button.disabled=true;
   label.textContent='Starting…';
   notice.textContent='';
   let stream;
   try{
     const mimeType=['video/webm;codecs=vp8','video/webm'].find(t=>MediaRecorder.isTypeSupported(t));
     if(!mimeType)throw Error('WebM recording unavailable');
     const canvas=document.createElement('canvas');
     canvas.width=2*Math.ceil(innerWidth/2);
     canvas.height=2*Math.ceil(innerHeight/2);
     const ctx=canvas.getContext('2d');
     await paint(ctx,redraw);
     stream=canvas.captureStream(6);
     const rec=new MediaRecorder(stream,{mimeType,videoBitsPerSecond:4000000});
     const {name,directory}=await post('start');
     const partial=directory+'/'+name+'.partial.webm';
     let offset=0,queued=0,chain=Promise.resolve(),failure,writeError;
     const run={rec};
     async function write(blob){
       const headers={'X-Recording':name,'X-Offset':String(offset)};
       for(let i=0;;i++){
         try{return await post('write',headers,blob)}
         catch(e){if(i===2)throw e;await new Promise(r=>setTimeout(r,500*(i+1)))}
       }
     }
     function interrupt(e){
       failure=e;
       if(rec.state==='recording')stop();
     }
     rec.ondataavailable=({data})=>{
       if(!data.size||writeError)return;
       queued+=data.size;
       chain=chain.then(async()=>{
         if(writeError)return;
         for(let at=0;at<data.size;at+=4*1024*1024){
           const piece=data.slice(at,at+4*1024*1024);
           const ack=await write(piece);
           if(ack.offset!==offset+piece.size)throw Error('Write not confirmed');
           offset=ack.offset;
           queued-=piece.size;
         }
       }).catch(e=>{writeError=e;interrupt(e)});
       if(queued>32*1024*1024)interrupt(Error('Disk writes falling behind'));
     };
     rec.onerror=e=>interrupt(e.error||Error('Encoder stopped'));
     rec.onstop=async()=>{
       clearTimeout(run.timer);
       stream.getTracks().forEach(t=>t.stop());
       await chain;
       try{
         if(writeError||failure||!offset)throw writeError||failure||Error('No frames recorded');
         const {path}=await write(null);
         button.title='Last saved · '+path;
         notify('Saved · '+path);
       }catch(e){
         button.title=e.message;
         notify('Recording interrupted · '+e.message+' · '+(offset?'Last confirmed '+offset+' bytes · '+partial:'No video confirmed'),true);
       }finally{reset()}
     };
     rec.start(1000);
     active=run;
     button.setAttribute('aria-pressed','true');
     button.title='Stop and save · '+partial;
     button.disabled=false;
     notify('Recording to '+directory);
     const start=performance.now();
     async function tick(){
       if(active!==run||rec.state!=='recording')return;
       const s=Math.floor((performance.now()-start)/1000);
       label.textContent=[Math.floor(s/60),s%60].map(x=>String(x).padStart(2,'0')).join(':');
       try{await paint(ctx,redraw)}catch(e){interrupt(e);return}
       if(active===run&&rec.state==='recording')run.timer=setTimeout(tick,160);
     }
     tick();
   }catch(e){
     stream?.getTracks().forEach(t=>t.stop());
     reset();
     notify('Could not start recording · '+e.message,true);
   }
 };
 window.addEventListener('beforeunload',e=>{if(active){e.preventDefault();e.returnValue=true}});
}
