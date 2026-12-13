export type DetectedRegion = {
  id: number
  left: number
  top: number
  width: number
  height: number
  area: number
}

export async function detectForegroundRegions(blob: Blob, threshold = 48, minAreaFraction = 0.00035): Promise<DetectedRegion[]> {
  const url = URL.createObjectURL(blob)
  try {
    const image = new Image()
    image.src = url
    await new Promise<void>((resolve, reject) => {
      image.onload = () => resolve()
      image.onerror = () => reject(new Error('Impossibile leggere la fotografia per l’analisi.'))
    })
    const scale = Math.min(1, 320 / Math.max(image.naturalWidth, image.naturalHeight))
    const width = Math.max(1, Math.round(image.naturalWidth * scale))
    const height = Math.max(1, Math.round(image.naturalHeight * scale))
    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const context = canvas.getContext('2d', { willReadFrequently: true })
    if (!context) throw new Error('Canvas non disponibile in questo browser.')
    context.drawImage(image, 0, 0, width, height)
    const pixels = context.getImageData(0, 0, width, height).data
    const border: number[][] = []
    const stride = Math.max(1, Math.floor(Math.max(width, height) / 80))
    for (let x = 0; x < width; x += stride) {
      for (const y of [0, height - 1]) {
        const i = (y * width + x) * 4
        border.push([pixels[i], pixels[i + 1], pixels[i + 2]])
      }
    }
    for (let y = 0; y < height; y += stride) {
      for (const x of [0, width - 1]) {
        const i = (y * width + x) * 4
        border.push([pixels[i], pixels[i + 1], pixels[i + 2]])
      }
    }
    const median = (values: number[]) => values.sort((a, b) => a - b)[Math.floor(values.length / 2)] ?? 255
    const bg = [0, 1, 2].map(channel => median(border.map(pixel => pixel[channel])))
    const total = width * height
    const mask = new Uint8Array(total)
    for (let p = 0; p < total; p++) {
      const i = p * 4
      const distance = Math.sqrt((pixels[i] - bg[0]) ** 2 + (pixels[i + 1] - bg[1]) ** 2 + (pixels[i + 2] - bg[2]) ** 2)
      if (distance > threshold) mask[p] = 1
    }
    const visited = new Uint8Array(total)
    const regions: DetectedRegion[] = []
    const minArea = Math.max(3, Math.floor(total * minAreaFraction))
    const maxArea = Math.floor(total * 0.45)
    for (let start = 0; start < total; start++) {
      if (!mask[start] || visited[start]) continue
      const queue = [start]
      visited[start] = 1
      let head = 0, minX = width, minY = height, maxX = 0, maxY = 0, area = 0
      while (head < queue.length) {
        const current = queue[head++]
        const x = current % width, y = Math.floor(current / width)
        minX = Math.min(minX, x); minY = Math.min(minY, y)
        maxX = Math.max(maxX, x); maxY = Math.max(maxY, y); area++
        const neighbors = [x > 0 ? current - 1 : -1, x + 1 < width ? current + 1 : -1, y > 0 ? current - width : -1, y + 1 < height ? current + width : -1]
        for (const next of neighbors) {
          if (next >= 0 && mask[next] && !visited[next]) { visited[next] = 1; queue.push(next) }
        }
      }
      if (area >= minArea && area <= maxArea) regions.push({
        id: regions.length + 1,
        left: minX / width * 100,
        top: minY / height * 100,
        width: (maxX - minX + 1) / width * 100,
        height: (maxY - minY + 1) / height * 100,
        area,
      })
    }
    return regions.sort((a, b) => b.area - a.area).slice(0, 80).map((region, index) => ({ ...region, id: index + 1 }))
  } finally {
    URL.revokeObjectURL(url)
  }
}
