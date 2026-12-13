import { cpSync, existsSync, mkdirSync, readdirSync } from 'node:fs'
import { join } from 'node:path'

const source = join(process.cwd(), 'node_modules', 'onnxruntime-web', 'dist')
const target = join(process.cwd(), 'public', 'ort')
if (!existsSync(source)) {
  console.error('onnxruntime-web distribution folder not found.')
  process.exit(1)
}
mkdirSync(target, { recursive: true })
const assets = readdirSync(source).filter(name => /\.wasm$|\.mjs$/.test(name))
for (const name of assets) cpSync(join(source, name), join(target, name))
if (!assets.some(name => name.endsWith('.wasm'))) {
  throw new Error('No ONNX Runtime WebAssembly files were copied.')
}
console.log(`Copied ${assets.length} ONNX Runtime browser assets to public/ort.`)
