export type SavedScan = {
  id: string
  name: string
  createdAt: number
  width: number
  height: number
  blob: Blob
}

const DB_NAME = 'lego-ai-builder-db'
const DB_VERSION = 1
const STORE = 'scans'

function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION)
    request.onupgradeneeded = () => {
      const db = request.result
      if (!db.objectStoreNames.contains(STORE)) db.createObjectStore(STORE, { keyPath: 'id' })
    }
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error ?? new Error('Impossibile aprire il database locale.'))
  })
}

export async function saveScan(scan: SavedScan): Promise<void> {
  const db = await openDatabase()
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE, 'readwrite')
    tx.objectStore(STORE).put(scan)
    tx.oncomplete = () => resolve()
    tx.onerror = () => reject(tx.error ?? new Error('Salvataggio non riuscito.'))
    tx.onabort = () => reject(tx.error ?? new Error('Salvataggio annullato.'))
  })
  db.close()
}

export async function listScans(): Promise<Omit<SavedScan, 'blob'>[]> {
  const db = await openDatabase()
  const items = await new Promise<SavedScan[]>((resolve, reject) => {
    const request = db.transaction(STORE, 'readonly').objectStore(STORE).getAll()
    request.onsuccess = () => resolve(request.result as SavedScan[])
    request.onerror = () => reject(request.error ?? new Error('Lettura archivio non riuscita.'))
  })
  db.close()
  return items.sort((a, b) => b.createdAt - a.createdAt).map(({ blob: _blob, ...item }) => item)
}

export async function getScan(id: string): Promise<SavedScan | undefined> {
  const db = await openDatabase()
  const item = await new Promise<SavedScan | undefined>((resolve, reject) => {
    const request = db.transaction(STORE, 'readonly').objectStore(STORE).get(id)
    request.onsuccess = () => resolve(request.result as SavedScan | undefined)
    request.onerror = () => reject(request.error ?? new Error('Lettura immagine non riuscita.'))
  })
  db.close()
  return item
}

export async function deleteScan(id: string): Promise<void> {
  const db = await openDatabase()
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE, 'readwrite')
    tx.objectStore(STORE).delete(id)
    tx.oncomplete = () => resolve()
    tx.onerror = () => reject(tx.error ?? new Error('Eliminazione non riuscita.'))
  })
  db.close()
}

export async function preprocessPhoto(file: File): Promise<{ blob: Blob; width: number; height: number }> {
  const sourceUrl = URL.createObjectURL(file)
  try {
    const image = new Image()
    image.src = sourceUrl
    await new Promise<void>((resolve, reject) => {
      image.onload = () => resolve()
      image.onerror = () => reject(new Error('Il file selezionato non è un’immagine leggibile.'))
    })
    const scale = Math.min(1, 1600 / Math.max(image.naturalWidth, image.naturalHeight))
    const width = Math.max(1, Math.round(image.naturalWidth * scale))
    const height = Math.max(1, Math.round(image.naturalHeight * scale))
    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const context = canvas.getContext('2d', { alpha: false })
    if (!context) throw new Error('Il browser non supporta l’elaborazione locale delle immagini.')
    context.fillStyle = '#ffffff'
    context.fillRect(0, 0, width, height)
    context.drawImage(image, 0, 0, width, height)
    const blob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(result => result ? resolve(result) : reject(new Error('Conversione immagine non riuscita.')), 'image/jpeg', 0.84)
    })
    return { blob, width, height }
  } finally {
    URL.revokeObjectURL(sourceUrl)
  }
}
