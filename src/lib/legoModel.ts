import * as ort from 'onnxruntime-web'

type PartCatalogEntry = {
  status: 'matched' | 'alias_group' | 'not_found'
  candidates: { partNum: string; name: string; category: string }[]
}

type PartCatalogMetadata = {
  version: number
  parts: Record<string, PartCatalogEntry>
}

type ModelMetadata = {
  image_size?: number
  classes: string[]
  normalization?: { mean?: number[]; std?: number[] }
  confidence_threshold?: number
}

export type ModelPrediction = {
  label: string
  confidence: number
  alternatives: { label: string; confidence: number }[]
  partInfo?: PartCatalogEntry
}

type DetectorMetadata = {
  input_name?: string
  input_shape?: number[]
  score_threshold?: number
}

let sessionPromise: Promise<{ session: ort.InferenceSession; metadata: ModelMetadata; partCatalog?: PartCatalogMetadata }> | null = null
let detectorSessionPromise: Promise<{ session: ort.InferenceSession; metadata: DetectorMetadata }> | null = null

function configureRuntime() {
  ort.env.wasm.wasmPaths = new URL(`${import.meta.env.BASE_URL}ort/`, window.location.href).toString()
  ort.env.wasm.numThreads = 1
}

function modelBase() {
  return new URL(`${import.meta.env.BASE_URL}models/`, window.location.href).toString()
}

async function loadModel() {
  const base = modelBase()
  const [metadataResponse, modelResponse, partCatalogResponse] = await Promise.all([
    fetch(`${base}lego-classifier.json`, { cache: 'no-cache' }),
    fetch(`${base}lego-classifier.onnx`, { cache: 'no-cache' }),
    fetch(`${base}lego-part-catalog.json`, { cache: 'no-cache' }).catch(() => undefined),
  ])
  if (!metadataResponse.ok || !modelResponse.ok) {
    const failed = !metadataResponse.ok ? `metadati HTTP ${metadataResponse.status}` : `modello ONNX HTTP ${modelResponse.status}`
    throw new Error(`Classificatore LEGO non caricato: ${failed}. Verifica rete e pubblicazione dei modelli.`)
  }
  const metadata = await metadataResponse.json() as ModelMetadata
  const partCatalog = partCatalogResponse?.ok ? await partCatalogResponse.json() as PartCatalogMetadata : undefined
  if (!Array.isArray(metadata.classes) || metadata.classes.length < 2) {
    throw new Error('Metadati del modello non validi.')
  }
  const bytes = await modelResponse.arrayBuffer()
  configureRuntime()
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  })
  return { session, metadata, partCatalog }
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
  const { session, metadata, partCatalog } = await getModel()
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
      // Abstain rather than invent a part ID when confidence is below the
      // threshold calibrated on the classifier validation split.
      if (probabilities[ranked[0] ? metadata.classes.indexOf(best.label) : 0] < (metadata.confidence_threshold ?? 0)) return null
      return {
        label: best.label,
        confidence: Math.round(best.confidence * 1000) / 10,
        alternatives: ranked.slice(1).map(item => ({
          label: item.label,
          confidence: Math.round(item.confidence * 1000) / 10,
        })),
        partInfo: partCatalog?.parts[best.label],
      }
    })
  } finally {
    URL.revokeObjectURL(url)
  }
}

export function resetModelSession() {
  sessionPromise = null
  detectorSessionPromise = null
}

async function loadDetector() {
  configureRuntime()
  const base = modelBase()
  const [metadataResponse, modelResponse] = await Promise.all([
    fetch(`${base}lego-detector.json`, { cache: 'no-cache' }),
    fetch(`${base}lego-detector.onnx`, { cache: 'no-cache' }),
  ])
  if (!metadataResponse.ok || !modelResponse.ok) {
    const failed = !metadataResponse.ok ? `metadati HTTP ${metadataResponse.status}` : `modello ONNX HTTP ${modelResponse.status}`
    throw new Error(`Rilevatore LEGO non caricato: ${failed}. Verifica rete e pubblicazione dei modelli.`)
  }
  const metadata = await metadataResponse.json() as DetectorMetadata
  const bytes = await modelResponse.arrayBuffer()
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  })
  return { session, metadata }
}

async function getDetector() {
  if (!detectorSessionPromise) {
    detectorSessionPromise = loadDetector().catch(error => {
      detectorSessionPromise = null
      throw error
    })
  }
  return detectorSessionPromise
}

export async function detectPieceRegions(imageBlob: Blob): Promise<{
  id: number
  left: number
  top: number
  width: number
  height: number
  area: number
}[]> {
  const { session, metadata } = await getDetector()
  const imageSize = metadata.input_shape?.[2] ?? 640
  const url = URL.createObjectURL(imageBlob)
  try {
    const image = new Image()
    image.src = url
    await new Promise<void>((resolve, reject) => {
      image.onload = () => resolve()
      image.onerror = () => reject(new Error('Impossibile caricare la foto per il rilevatore AI.'))
    })

    const scale = Math.min(imageSize / image.naturalWidth, imageSize / image.naturalHeight)
    const resizedWidth = Math.max(1, Math.round(image.naturalWidth * scale))
    const resizedHeight = Math.max(1, Math.round(image.naturalHeight * scale))
    const offsetX = Math.floor((imageSize - resizedWidth) / 2)
    const offsetY = Math.floor((imageSize - resizedHeight) / 2)
    const canvas = document.createElement('canvas')
    canvas.width = imageSize
    canvas.height = imageSize
    const context = canvas.getContext('2d', { willReadFrequently: true })
    if (!context) throw new Error('Canvas non disponibile per il rilevatore AI.')
    // Match torchvision's normalized-zero padding: RGB ImageNet mean becomes zero after model normalization.
    context.fillStyle = 'rgb(124, 116, 104)'
    context.fillRect(0, 0, imageSize, imageSize)
    context.drawImage(image, 0, 0, image.naturalWidth, image.naturalHeight, offsetX, offsetY, resizedWidth, resizedHeight)

    const pixels = context.getImageData(0, 0, imageSize, imageSize).data
    const plane = imageSize * imageSize
    const input = new Float32Array(3 * plane)
    for (let pixel = 0; pixel < plane; pixel++) {
      const offset = pixel * 4
      input[pixel] = pixels[offset] / 255
      input[plane + pixel] = pixels[offset + 1] / 255
      input[2 * plane + pixel] = pixels[offset + 2] / 255
    }

    const output = await session.run({
      [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, imageSize, imageSize]),
    })
    const boxes = output.boxes?.data as Float32Array | undefined
    const scores = output.scores?.data as Float32Array | undefined
    const labels = output.labels?.data as BigInt64Array | Int32Array | Float32Array | undefined
    if (!boxes || !scores || !labels) throw new Error('Output del rilevatore AI non valido.')

    const threshold = metadata.score_threshold ?? 0.5
    const candidates: { left: number; top: number; width: number; height: number; area: number; score: number }[] = []
    const count = Math.min(scores.length, Math.floor(boxes.length / 4), labels.length)
    for (let index = 0; index < count; index++) {
      if (Number(labels[index]) !== 1 || scores[index] < threshold) continue
      const x1 = Math.max(offsetX, Math.min(imageSize, boxes[index * 4]))
      const y1 = Math.max(offsetY, Math.min(imageSize, boxes[index * 4 + 1]))
      const x2 = Math.max(offsetX, Math.min(imageSize, boxes[index * 4 + 2]))
      const y2 = Math.max(offsetY, Math.min(imageSize, boxes[index * 4 + 3]))
      if (x2 <= x1 || y2 <= y1) continue
      const left = Math.max(0, Math.min(100, (x1 - offsetX) / resizedWidth * 100))
      const top = Math.max(0, Math.min(100, (y1 - offsetY) / resizedHeight * 100))
      const width = Math.max(0, Math.min(100 - left, (x2 - x1) / resizedWidth * 100))
      const height = Math.max(0, Math.min(100 - top, (y2 - y1) / resizedHeight * 100))
      candidates.push({
        left, top, width, height,
        area: Math.round(width / 100 * image.naturalWidth * height / 100 * image.naturalHeight),
        score: scores[index],
      })
    }

    return candidates
      .sort((a, b) => b.score - a.score)
      .slice(0, 20)
      .map(({ score: _score, ...region }, index) => ({ id: index + 1, ...region }))
  } finally {
    URL.revokeObjectURL(url)
  }
}
