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
if (!Array.isArray(metadata.classes) || metadata.classes.length < 2 || !output || output.data.length !== metadata.classes.length) {
  throw new Error('ONNX Runtime WASM smoke test returned an unexpected output shape or invalid class metadata.')
}
if (!Array.from(output.data).every(Number.isFinite)) {
  throw new Error('ONNX Runtime WASM classifier returned non-finite logits.')
}
console.log(JSON.stringify({
  status: 'passed',
  execution_provider: 'wasm',
  classes: metadata.classes.length,
  output_values: output.data.length,
  input_shape: [1, 3, size, size],
}))

const detectorModelPath = resolve('public/models/lego-detector.onnx')
const detectorMetadataPath = resolve('public/models/lego-detector.json')
const detectorBytes = new Uint8Array(await readFile(detectorModelPath))
const detectorMetadata = JSON.parse(await readFile(detectorMetadataPath, 'utf8'))
const detectorSession = await ort.InferenceSession.create(detectorBytes, {
  executionProviders: ['wasm'],
  graphOptimizationLevel: 'all',
})
const detectorSize = detectorMetadata.input_shape?.[2] ?? 640
const detectorInput = new ort.Tensor(
  'float32',
  new Float32Array(3 * detectorSize * detectorSize),
  [1, 3, detectorSize, detectorSize],
)
console.log(JSON.stringify({
  detector_session: "created",
  detector_inputs: detectorSession.inputNames.map(name => ({
    name,
    dims: detectorSession.inputMetadata[name]?.dimensions,
  })),
  detector_outputs: detectorSession.outputNames.map(name => ({
    name,
    dims: detectorSession.outputMetadata[name]?.dimensions,
  })),
}))
let detectorResult
try {
  detectorResult = await detectorSession.run({ [detectorSession.inputNames[0]]: detectorInput })
} catch (error) {
  const detail = error instanceof Error ? error.stack ?? error.message : String(error)
  throw new Error(`ONNX Runtime WASM detector inference failed: ${detail}`)
}
const boxes = detectorResult.boxes
const scores = detectorResult.scores
const labels = detectorResult.labels
if (!boxes || !scores || !labels || boxes.dims.length !== 2 || boxes.dims[1] !== 4 ||
    scores.data.length !== labels.data.length || boxes.dims[0] !== scores.data.length ||
    !Array.from(boxes.data).every(Number.isFinite) || !Array.from(scores.data).every(Number.isFinite)) {
  throw new Error('ONNX Runtime WASM detector smoke test returned inconsistent outputs.')
}
console.log(JSON.stringify({
  detector_status: 'passed',
  execution_provider: 'wasm',
  detector_input_shape: [1, 3, detectorSize, detectorSize],
  detector_outputs: { boxes: boxes.dims, scores: scores.dims, labels: labels.dims },
}))
await detectorSession.release()
