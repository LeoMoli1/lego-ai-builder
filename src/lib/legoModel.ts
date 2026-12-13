import * as ort from 'onnxruntime-web'

type ModelMetadata = {
  image_size?: number
  classes: string[]
  normalization?: { mean?: number[]; std?: number[] }
}

export type ModelPrediction = {
  label: string
  confidence: number
  alternatives: { label: string; confidence: number }[]
}

let sessionPromise: Promise<{ session: ort.InferenceSession; metadata: ModelMetadata }> | null = null

function modelBase() {
  return new URL(`${import.meta.env.BASE_URL}models/`, window.location.href).toString()
}

async function loadModel() {
  const base = modelBase()
  const [metadataResponse, modelResponse] = await Promise.all([
    fetch(`${base}lego-classifier.json`, { cache: 'no-cache' }),
    fetch(`${base}lego-classifier.onnx`, { cache: 'no-cache' }),
  ])
  if (!metadataResponse.ok || !modelResponse.ok) {
    throw new Error('Modello AI non ancora pubblicato: uso le analisi locali di base.')
  }
  const metadata = await metadataResponse.json() as ModelMetadata
  if (!Array.isArray(metadata.classes) || metadata.classes.length < 2) {
    throw new Error('Metadati del modello non validi.')
  }
  const bytes = await modelResponse.arrayBuffer()
  ort.env.wasm.wasmPaths = new URL(`${import.meta.env.BASE_URL}ort/`, window.location.href).toString()
  ort.env.wasm.numThreads = 1
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  })
  return { session, metadata }
}

async function getModel() {
  if (!sessionPromise) {
    sessionPromise = loadModel().catch(error => {
      sessionPromise = null
      throw error
    })
  }
  return sessionPromise
}

function softmax(logits: number[]) {
  const max = Math.max(...logits)
  const values = logits.map(value => Math.exp(value - max))
  const sum = values.reduce((total, value) => total + value, 0) || 1
  return values.map(value => value / sum)
}

export async function classifyRegions(
  imageBlob: Blob,
  regions: { left: number; top: number; width: number; height: number }[],
): Promise<(ModelPrediction | null)[]> {
  if (!regions.length) return []
  const { session, metadata } = await getModel()
  const imageSize = metadata.image_size ?? 224
  const url = URL.createObjectURL(imageBlob)
  try {
    const image = new Image()
    image.src = url
    await new Promise<void>((resolve, reject) => {
      image.onload = () => resolve()
      image.onerror = () => reject(new Error('Impossibile preparare i ritagli per il modello AI.'))
    })
    const plane = imageSize * imageSize
    const mean = metadata.normalization?.mean ?? [0.485, 0.456, 0.406]
    const std = metadata.normalization?.std ?? [0.229, 0.224, 0.225]
    const input = new Float32Array(regions.length * 3 * plane)

    regions.forEach((region, batchIndex) => {
      const sx = Math.max(0, Math.floor(region.left / 100 * image.naturalWidth))
      const sy = Math.max(0, Math.floor(region.top / 100 * image.naturalHeight))
      const sw = Math.max(1, Math.min(image.naturalWidth - sx, Math.ceil(region.width / 100 * image.naturalWidth)))
      const sh = Math.max(1, Math.min(image.naturalHeight - sy, Math.ceil(region.height / 100 * image.naturalHeight)))
      const canvas = document.createElement('canvas')
      canvas.width = imageSize
      canvas.height = imageSize
      const context = canvas.getContext('2d', { willReadFrequently: true })
      if (!context) throw new Error('Canvas non disponibile per il modello AI.')
      context.fillStyle = '#ffffff'
      context.fillRect(0, 0, imageSize, imageSize)
      context.drawImage(image, sx, sy, sw, sh, 0, 0, imageSize, imageSize)
      const pixels = context.getImageData(0, 0, imageSize, imageSize).data
      const batchOffset = batchIndex * 3 * plane
      for (let pixel = 0; pixel < plane; pixel++) {
        const offset = pixel * 4
        input[batchOffset + pixel] = (pixels[offset] / 255 - mean[0]) / std[0]
        input[batchOffset + plane + pixel] = (pixels[offset + 1] / 255 - mean[1]) / std[1]
        input[batchOffset + 2 * plane + pixel] = (pixels[offset + 2] / 255 - mean[2]) / std[2]
      }
    })

    const output = await session.run({
      [session.inputNames[0]]: new ort.Tensor('float32', input, [regions.length, 3, imageSize, imageSize]),
    })
    const logits = output[session.outputNames[0]].data as Float32Array
    const classCount = metadata.classes.length
    return regions.map((_, batchIndex) => {
      const row = Array.from(logits.slice(batchIndex * classCount, (batchIndex + 1) * classCount))
      const probabilities = softmax(row)
      const ranked = probabilities
        .map((confidence, index) => ({ label: metadata.classes[index] ?? `classe-${index}`, confidence }))
        .sort((a, b) => b.confidence - a.confidence)
        .slice(0, 5)
      const best = ranked[0]
      if (!best) return null
      return {
        label: best.label,
        confidence: Math.round(best.confidence * 1000) / 10,
        alternatives: ranked.slice(1).map(item => ({
          label: item.label,
          confidence: Math.round(item.confidence * 1000) / 10,
        })),
      }
    })
  } finally {
    URL.revokeObjectURL(url)
  }
}

export function resetModelSession() {
  sessionPromise = null
}
