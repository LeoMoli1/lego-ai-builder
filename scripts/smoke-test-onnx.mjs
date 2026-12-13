import * as ort from 'onnxruntime-web'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const modelPath = resolve('public/models/lego-classifier.onnx')
const metadataPath = resolve('public/models/lego-classifier.json')
const wasmDirectory = resolve('public/ort') + '/'
const metadata = JSON.parse(await readFile(metadataPath, 'utf8'))
const modelBytes = new Uint8Array(await readFile(modelPath))

ort.env.wasm.wasmPaths = pathToFileURL(wasmDirectory).href
ort.env.wasm.numThreads = 1

const session = await ort.InferenceSession.create(modelBytes, {
  executionProviders: ['wasm'],
  graphOptimizationLevel: 'all',
})
const size = metadata.image_size ?? 224
const input = new ort.Tensor('float32', new Float32Array(3 * size * size), [1, 3, size, size])
const result = await session.run({ [session.inputNames[0]]: input })
const output = result[session.outputNames[0]]
if (!output || output.data.length !== metadata.classes.length) {
  throw new Error('ONNX Runtime WASM smoke test returned an unexpected output shape.')
}
console.log(JSON.stringify({
  status: 'passed',
  execution_provider: 'wasm',
  classes: metadata.classes.length,
  output_values: output.data.length,
  input_shape: [1, 3, size, size],
}))
await session.release()
