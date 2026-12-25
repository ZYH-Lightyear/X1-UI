import { createServer } from 'node:http'
import { readFileSync, writeFileSync, statSync, createReadStream, renameSync } from 'node:fs'
import { dirname, resolve, extname } from 'node:path'
import { fileURLToPath } from 'node:url'

const base = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(base, '../..')
const site = resolve(base, 'site')
const file = resolve(base, 'catalog.json')
const catalog = () => JSON.parse(readFileSync(file, 'utf8'))
const port = Number(process.env.PORT || 18797)
const host = '127.0.0.1'
const mime = {'.css':'text/css', '.js':'text/javascript', '.html':'text/html', '.png':'image/png', '.jpg':'image/jpeg', '.mp4':'video/mp4', '.webm':'video/webm'}
const media = (run, i) => '/media/' + run.id + '/' + i

function publicCatalog() {
  const data = catalog()
  for (const run of data.runs) {
    run.views = Object.keys(run.views || {}).map((name, i) => ({ name, src: media(run, i) }))
  }
  return { ...data, editable: true }
}

function stream(req, res, path) {
  const size = statSync(path).size
  const headers = {'Content-Type':mime[extname(path)],'Accept-Ranges':'bytes'}
  const range = req.headers.range?.match(/^bytes=(\d*)-(\d*)$/)
  let start = 0, end = size-1
  if (range) {
    start = range[1] ? Number(range[1]) : Math.max(0, size-Number(range[2]))
    if (range[1] && range[2]) end = Math.min(end, Number(range[2]))
    if (start > end) return res.writeHead(416,{'Content-Range':'bytes */'+size}).end()
    headers['Content-Range'] = 'bytes '+start+'-'+end+'/'+size
  }
  res.writeHead(range ? 206 : 200, {...headers, 'Content-Length':end-start+1})
  if (req.method === 'HEAD') return res.end()
  const input = createReadStream(path,{start,end})
  res.on('close',()=>input.destroy())
  input.pipe(res)
}

export function createPolicyEvalServer() {
  return createServer(async (req,res)=>{
    const addr = req.socket?.localPort || port
    const origin = 'http://'+host+':'+addr
    const path = new URL(req.url,origin).pathname
    try {
      if (req.method === 'PUT' && path.startsWith('/review/') && req.headers.origin === origin) {
        let body = ''
        for await (const chunk of req.setEncoding('utf8')) body += chunk
        const {result,note,link} = JSON.parse(body)
        if (link && !/^https?:\/\//i.test(link)) return res.writeHead(400).end()
        const data = catalog()
        const run = data.runs.find(r=>r.id===path.slice(8))
        Object.assign(run, {result,note,link})
        writeFileSync(file+'.tmp',JSON.stringify(data,null,2)+'\n')
        renameSync(file+'.tmp',file)
        return res.writeHead(204).end()
      }
      if (!['GET','HEAD'].includes(req.method)) return res.writeHead(405).end()
      if (path==='/catalog.json') return res.writeHead(200,{'Content-Type':'application/json','Cache-Control':'no-store'}).end(JSON.stringify(publicCatalog()))
      if (path.startsWith('/media/')) {
        const [,,id,index] = path.split('/')
        const run = catalog().runs.find(r=>r.id===id)
        const target = resolve(ROOT, Object.values(run.views)[index])
        if (!target.startsWith(ROOT + '/')) return res.writeHead(403).end()
        return stream(req,res,target)
      }
      const filename = resolve(site, path==='/'?'index.html':path.slice(1))
      if (filename.startsWith(site+'/') && mime[extname(filename)]) return stream(req,res,filename)
      res.writeHead(404).end()
    } catch (error) {
      console.error(error.message)
      res.writeHead(404).end()
    }
  })
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  createPolicyEvalServer().listen(port,host,()=>console.log('http://'+host+':'+port))
}
