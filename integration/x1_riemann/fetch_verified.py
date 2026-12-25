"""Fetch pinned public wheels. Only PyPI SHA-256 verified wheels are installed."""
import hashlib, json, subprocess, concurrent.futures as cf, pathlib, sys, time, shutil
from urllib.parse import unquote
P=pathlib.Path('wheels')
P.mkdir(exist_ok=True)
M=['https://mirrors.cloud.tencent.com/pypi','https://mirrors.aliyun.com/pypi','https://pypi.mirrors.ustc.edu.cn','https://pypi.tuna.tsinghua.edu.cn','https://files.pythonhosted.org']
def sha(f):
 h=hashlib.sha256()
 with f.open('rb') as stream:
  for b in iter(lambda:stream.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def segment(t):
 url,fn,lo,hi,size,idx=t
 length=hi-lo+1
 if fn.exists() and fn.stat().st_size==length:return fn
 for j in range(8):
  host=M[(idx+j)%3] if j<3 else M[(j if j<5 else j-5)]
  dest=host+'/packages/'+url.split('/packages/')[1]
  r=subprocess.run(['curl','-fsL','--proto','=https','--connect-timeout','8','--max-time','65','--speed-limit','35000','--speed-time','15','--max-filesize',str(length),'-o',str(fn)]+(['--range',f'{lo}-{hi}'] if length!=size else [])+[dest])
  if not r.returncode and fn.stat().st_size==length:return fn
  time.sleep(.3)
 raise RuntimeError(fn.name)
def main():
 jobs={}
 with cf.ThreadPoolExecutor(24) as pool:
  for i,(url,h,size) in enumerate(json.load(open('wheels.json'))):
   assert url.startswith('https://files.pythonhosted.org/')
   f=P/unquote(url.rsplit('/',1)[1])
   if f.exists() and sha(f)==h:continue
   inc=10*1024*1024
   jobs[f]=(h,[pool.submit(segment,(url,P/(f.name+f'.{lo}'),lo,min(size,lo+inc)-1,size,(lo//inc+i)%3)) for lo in range(0,size,inc)])
  fails=[]
  for f,(h,parts) in jobs.items():
   try:
    tmp=f.with_suffix('.tmp')
    with tmp.open('wb') as w:
     for p in parts:
      with p.result().open('rb') as r:shutil.copyfileobj(r,w,1<<20)
    if sha(tmp)!=h:
     for p in parts:p.result().unlink()
     raise ValueError('checksum')
    tmp.replace(f)
    for p in parts:p.result().unlink()
    print('verified',f.name,flush=True)
   except Exception as e:print('failed',f.name,str(e),flush=True);fails.append(f)
  return int(bool(fails))
sys.exit(main())
