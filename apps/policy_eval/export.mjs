import { readFileSync, writeFileSync, cpSync, copyFileSync, constants, mkdirSync, statSync, utimesSync } from 'node:fs'
import { dirname, resolve, extname } from 'node:path'
import { fileURLToPath } from 'node:url'

const base = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(base, '../..')
const bundle = process.argv.includes('--portable')
const out = resolve(base, bundle ? 'portable' : 'dist')
const data = JSON.parse(readFileSync(resolve(base,'catalog.json'), 'utf8'))
cpSync(resolve(base,'site'), out, {recursive:true})
if (bundle) mkdirSync(resolve(out,'videos'),{recursive:true})
for(const r of data.runs) {
  const first = Object.entries(r.views || {})[0]
  r.views = []
  if (!bundle || !first) continue
  const [name,file] = first
  const src = 'videos/'+r.policy+'-'+r.id+extname(file)
  const input = resolve(ROOT, file), target = resolve(out, src)
  const original = statSync(input), existing = statSync(target,{throwIfNoEntry:false})
  if (existing?.size !== original.size || existing.mtimeMs < original.mtimeMs) {
    copyFileSync(input,target,constants.COPYFILE_FICLONE)
    utimesSync(target,original.atime,original.mtime)
  }
  r.views.push({name,src})
}
writeFileSync(resolve(out,'catalog.js'),'window.archive = '+ JSON.stringify(data)+'\n')
const html = resolve(out,'index.html')
writeFileSync(html,readFileSync(html,'utf8').replace('<script type="module"', '<script defer src="catalog.js"></script>\n<script defer'))
console.log(resolve(out,'index.html'))
