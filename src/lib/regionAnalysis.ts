import { PART_CATALOG } from '../data/partsCatalog'
import type { DetectedRegion } from './segmentPhoto'

export const COLOR_PALETTE = [
  { name: 'Rosso', rgb: [196, 40, 27] },
  { name: 'Blu', rgb: [13, 105, 171] },
  { name: 'Giallo', rgb: [245, 205, 47] },
  { name: 'Verde', rgb: [35, 120, 65] },
  { name: 'Nero', rgb: [35, 39, 42] },
  { name: 'Bianco', rgb: [235, 236, 232] },
  { name: 'Grigio', rgb: [135, 145, 150] },
  { name: 'Marrone', rgb: [88, 57, 39] },
  { name: 'Arancione', rgb: [218, 133, 65] },
  { name: 'Altro', rgb: [160, 140, 160] },
] as const

export type RegionHint = {
  suggestedColor: string
  colorConfidence: number
  suggestedCatalogId: string
  shapeConfidence: number
}

export async function analyzeRegionHints(blob: Blob, regions: DetectedRegion[]): Promise<RegionHint[]> {
  if (!regions.length) return []
  const url = URL.createObjectURL(blob)
  try {
    const image = new Image()
    image.src = url
    await new Promise<void>((resolve, reject) => {
      image.onload = () => resolve()
      image.onerror = () => reject(new Error('Impossibile analizzare i colori della foto.'))
    })
    const canvas = document.createElement('canvas')
    canvas.width = image.naturalWidth
    canvas.height = image.naturalHeight
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) throw new Error('Canvas non disponibile per l’analisi dei colori.')
    ctx.drawImage(image, 0, 0)
    return regions.map(region => {
      const x = Math.max(0, Math.floor(region.left / 100 * canvas.width))
      const y = Math.max(0, Math.floor(region.top / 100 * canvas.height))
      const w = Math.max(1, Math.min(canvas.width - x, Math.ceil(region.width / 100 * canvas.width)))
      const h = Math.max(1, Math.min(canvas.height - y, Math.ceil(region.height / 100 * canvas.height)))
      const insetX = Math.floor(w * 0.2), insetY = Math.floor(h * 0.2)
      const sampleW = Math.max(1, w - insetX * 2), sampleH = Math.max(1, h - insetY * 2)
      const data = ctx.getImageData(x + insetX, y + insetY, sampleW, sampleH).data
      const samples: number[][] = []
      const step = Math.max(1, Math.floor(Math.sqrt(sampleW * sampleH / 500)))
      for (let py = 0; py < sampleH; py += step) for (let px = 0; px < sampleW; px += step) {
        const i = (py * sampleW + px) * 4
        samples.push([data[i], data[i + 1], data[i + 2]])
      }
      const avg = [0, 1, 2].map(channel => samples.reduce((sum, rgb) => sum + rgb[channel], 0) / Math.max(1, samples.length))
      const ranked = COLOR_PALETTE.map(color => ({
        name: color.name,
        distance: Math.sqrt(color.rgb.reduce((sum, value, channel) => sum + (value - avg[channel]) ** 2, 0)),
      })).sort((a, b) => a.distance - b.distance)
      const suggestedColor = ranked[0]?.name ?? 'Altro'
      const colorConfidence = Math.max(0, Math.min(1, 1 - (ranked[0]?.distance ?? 255) / 300))
      const boxWidth = region.width / 100 * canvas.width
      const boxHeight = region.height / 100 * canvas.height
      const ratio = Math.max(boxWidth / Math.max(boxHeight, 0.01), boxHeight / Math.max(boxWidth, 0.01))
      const candidates = PART_CATALOG.map(part => {
        const partRatio = Math.max(part.widthStuds / part.lengthStuds, part.lengthStuds / part.widthStuds)
        const error = Math.abs(Math.log(ratio / partRatio))
        return { id: part.id, error }
      }).sort((a, b) => a.error - b.error)
      const best = candidates[0]
      const next = candidates[1]
      const shapeConfidence = best ? Math.max(0, Math.min(1, 1 - best.error / 1.4)) : 0
      return {
        suggestedColor,
        colorConfidence: Math.round(colorConfidence * 100),
        suggestedCatalogId: best?.id ?? PART_CATALOG[0].id,
        shapeConfidence: Math.round(shapeConfidence * 100),
      }
    })
  } finally {
    URL.revokeObjectURL(url)
  }
}
