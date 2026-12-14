import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { strToU8, zipSync } from 'fflate'
import { PART_CATALOG } from './data/partsCatalog'
import { deleteScan, getAnnotations, getScan, listScans, preprocessPhoto, saveAnnotations, saveScan, type SavedRegionAnnotation, type SavedScan } from './lib/photoStore'
import { detectForegroundRegions } from './lib/segmentPhoto'
import { analyzeRegionHints } from './lib/regionAnalysis'
import { classifyRegions, detectPieceRegions } from './lib/legoModel'

type Tab = 'home' | 'scanner' | 'inventory' | 'builds' | 'library'
type CatalogCandidate = { partNum: string; name: string; category: string }
type OfficialCatalogEntry = { status: 'matched' | 'alias_group' | 'not_found'; candidates: CatalogCandidate[] }
type OfficialCatalog = { version: number; classCount: number; counts: { matched: number; aliasGroups: number; notFound: number }; parts: Record<string, OfficialCatalogEntry> }
type Part = { id: string; catalogId?: string; partCode?: string; partCatalogInfo?: SavedRegionAnnotation['modelPartInfo']; name: string; color: string; quantity: number }
const KEY = 'lego-ai-builder-inventory-v1'
const starter: Part[] = []
const nav: { id: Tab; label: string; icon: string }[] = [
  { id: 'home', label: 'Home', icon: '⌂' }, { id: 'scanner', label: 'Scanner', icon: '▣' },
  { id: 'inventory', label: 'Pezzi', icon: '▦' }, { id: 'builds', label: 'Crea', icon: '◇' },
  { id: 'library', label: 'Libreria', icon: '▤' },
]
function readParts(): Part[] {
  try { const raw = localStorage.getItem(KEY); return raw ? JSON.parse(raw) as Part[] : starter } catch { return starter }
}
export default function App() {
  const [tab, setTab] = useState<Tab>('home')
  const [parts, setParts] = useState<Part[]>(readParts)
  const [photo, setPhoto] = useState<string | null>(null)
  const [photoName, setPhotoName] = useState('')
  const [photoDimensions, setPhotoDimensions] = useState<{ width: number; height: number } | null>(null)
  const [currentScanId, setCurrentScanId] = useState<string | null>(null)
  const [scans, setScans] = useState<Omit<SavedScan, 'blob'>[]>([])
  const [scanBusy, setScanBusy] = useState(false)
  const [analysisBusy, setAnalysisBusy] = useState(false)
  const [datasetBusy, setDatasetBusy] = useState(false)
  const [manualMode, setManualMode] = useState(false)
  const [draftBox, setDraftBox] = useState<{ left: number; top: number; width: number; height: number } | null>(null)
  const [drawOrigin, setDrawOrigin] = useState<{ x: number; y: number } | null>(null)
  const [regions, setRegions] = useState<SavedRegionAnnotation[]>([])
  const [contrastThreshold, setContrastThreshold] = useState(48)
  const [minRegionSize, setMinRegionSize] = useState(0.00035)
  const [pieceName, setPieceName] = useState(PART_CATALOG[0].name)
  const [pieceColor, setPieceColor] = useState('Rosso')
  const [pieceQty, setPieceQty] = useState('1')
  const [category, setCategory] = useState('Tutte')
  const [inventorySearch, setInventorySearch] = useState('')
  const [officialCatalog, setOfficialCatalog] = useState<OfficialCatalog | null>(null)
  const [officialCatalogSearch, setOfficialCatalogSearch] = useState('')
  const [notice, setNotice] = useState('La fotocamera e l’analisi locale sono pronte. I suggerimenti di colore e forma vanno confermati manualmente.')
  const inputRef = useRef<HTMLInputElement>(null)
  useEffect(() => { localStorage.setItem(KEY, JSON.stringify(parts)) }, [parts])
  useEffect(() => { listScans().then(setScans).catch(() => setNotice('Archivio foto non disponibile in questo browser.')) }, [])
  useEffect(() => {
    let active = true
    fetch(`${import.meta.env.BASE_URL}models/lego-part-catalog.json`, { cache: 'no-cache' })
      .then(response => { if (!response.ok) throw new Error('Catalogo non disponibile'); return response.json() as Promise<OfficialCatalog> })
      .then(data => { if (active) setOfficialCatalog(data) })
      .catch(() => { if (active) setOfficialCatalog(null) })
    return () => { active = false }
  }, [])
  useEffect(() => () => { if (photo) URL.revokeObjectURL(photo) }, [photo])
  const total = useMemo(() => parts.reduce((sum, p) => sum + p.quantity, 0), [parts])
  const officialCatalogResults = useMemo(() => {
    if (!officialCatalog) return []
    const query = officialCatalogSearch.trim().toLowerCase()
    return Object.entries(officialCatalog.parts)
      .filter(([code, entry]) => !query || code.toLowerCase().includes(query) || entry.candidates.some(item => `${item.partNum} ${item.name} ${item.category}`.toLowerCase().includes(query)))
      .slice(0, 20)
  }, [officialCatalog, officialCatalogSearch])
  async function onPhoto(file?: File) {
    if (!file) return
    setScanBusy(true)
    try {
      const processed = await preprocessPhoto(file)
      const scan: SavedScan = { id: crypto.randomUUID(), name: file.name, createdAt: Date.now(), width: processed.width, height: processed.height, blob: processed.blob }
      await saveScan(scan)
      if (photo) URL.revokeObjectURL(photo)
      setPhoto(URL.createObjectURL(processed.blob)); setPhotoName(file.name); setPhotoDimensions({ width: processed.width, height: processed.height }); setCurrentScanId(scan.id); setRegions([]); setManualMode(false); setDraftBox(null); setDrawOrigin(null)
      setScans(await listScans())
      setNotice(`Foto ottimizzata e salvata sul dispositivo (${processed.width} × ${processed.height} px). Non è ancora stata riconosciuta automaticamente.`)
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Errore durante l’elaborazione della foto.')
    } finally {
      setScanBusy(false)
    }
  }
  async function analyzeCurrentPhoto() {
    if (!photo) return
    setAnalysisBusy(true)
    try {
      const response = await fetch(photo)
      const blob = await response.blob()
      let detectorError = ''
      let detectedByModel: Awaited<ReturnType<typeof detectPieceRegions>> = []
      try { detectedByModel = await detectPieceRegions(blob) }
      catch (error) { detectorError = error instanceof Error ? error.message : String(error) }
      const usedDetector = detectedByModel.length > 0
      // The color-threshold fallback can mistake shadows, labels and table objects for bricks.
      // Keep it visibly marked as heuristic and preserve the detector error for diagnosis.
      const found = usedDetector ? detectedByModel : await detectForegroundRegions(blob, contrastThreshold, minRegionSize)
      const hints = await analyzeRegionHints(blob, found)
      // Limit the first on-device pass to the 12 largest candidate regions to keep iPhone memory use predictable.
      let classifierError = ''
      let modelPredictions: Awaited<ReturnType<typeof classifyRegions>> = []
      try { modelPredictions = await classifyRegions(blob, found.slice(0, 12)) }
      catch (error) { classifierError = error instanceof Error ? error.message : String(error) }
      const modelCount = modelPredictions.filter(Boolean).length
      const reviewed: SavedRegionAnnotation[] = found.map((region, index) => ({
        ...region,
        accepted: true,
        catalogId: hints[index]?.suggestedCatalogId ?? PART_CATALOG[0].id,
        color: hints[index]?.suggestedColor ?? 'Altro',
        suggestedCatalogId: hints[index]?.suggestedCatalogId ?? PART_CATALOG[0].id,
        suggestedColor: hints[index]?.suggestedColor ?? 'Altro',
        colorConfidence: hints[index]?.colorConfidence ?? 0,
        shapeConfidence: hints[index]?.shapeConfidence ?? 0,
        modelLabel: index < 12 ? modelPredictions[index]?.label : undefined,
        modelConfidence: index < 12 ? modelPredictions[index]?.confidence : undefined,
        modelAlternatives: index < 12 ? modelPredictions[index]?.alternatives : undefined,
        modelPartInfo: index < 12 ? modelPredictions[index]?.partInfo : undefined,
      }))
      setRegions(reviewed)
      if (currentScanId) await saveAnnotations(currentScanId, reviewed)
      setNotice(found.length ? `Analisi preliminare: ${found.length} aree candidate. ${usedDetector ? 'Rilevatore AI attivo.' : `Rilevatore AI non operativo: ${detectorError || 'nessun riquadro restituito'}. È stata usata la segmentazione euristica, che può includere oggetti estranei.`} ${modelCount ? `Classificatore AI: ${modelCount} suggerimenti da verificare.` : `Classificatore AI non operativo: ${classifierError || 'nessuna predizione restituita'}.`} Non aggiungere all’inventario aree che non siano singoli mattoncini.` : `Nessuna area distinta rilevata. ${detectorError ? `Errore rilevatore: ${detectorError}.` : ''} Prova con uno sfondo uniforme e pezzi ben separati.`)
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Analisi dell’immagine non riuscita.')
    } finally { setAnalysisBusy(false) }
  }
  function pointerPosition(event: ReactPointerEvent<HTMLDivElement>) {
    const rect = event.currentTarget.getBoundingClientRect()
    const x = Math.max(0, Math.min(100, (event.clientX - rect.left) / rect.width * 100))
    const y = Math.max(0, Math.min(100, (event.clientY - rect.top) / rect.height * 100))
    return { x, y }
  }
  function startManualBox(event: ReactPointerEvent<HTMLDivElement>) {
    if (!manualMode || !photo) return
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    const point = pointerPosition(event)
    setDrawOrigin(point)
    setDraftBox({ left: point.x, top: point.y, width: 0, height: 0 })
  }
  function moveManualBox(event: ReactPointerEvent<HTMLDivElement>) {
    if (!manualMode || !drawOrigin) return
    const point = pointerPosition(event)
    setDraftBox({
      left: Math.min(drawOrigin.x, point.x),
      top: Math.min(drawOrigin.y, point.y),
      width: Math.abs(point.x - drawOrigin.x),
      height: Math.abs(point.y - drawOrigin.y),
    })
  }
  async function finishManualBox(event: ReactPointerEvent<HTMLDivElement>) {
    if (!manualMode || !drawOrigin || !photo) return
    const point = pointerPosition(event)
    const box = {
      left: Math.min(drawOrigin.x, point.x),
      top: Math.min(drawOrigin.y, point.y),
      width: Math.abs(point.x - drawOrigin.x),
      height: Math.abs(point.y - drawOrigin.y),
    }
    setDraftBox(null)
    setDrawOrigin(null)
    if (box.width < 1 || box.height < 1) return
    const id = Math.max(0, ...regions.map(region => region.id)) + 1
    const region = { id, ...box, area: Math.round(box.width / 100 * (photoDimensions?.width ?? 320) * box.height / 100 * (photoDimensions?.height ?? 320)) }
    try {
      const response = await fetch(photo)
      const hints = await analyzeRegionHints(await response.blob(), [region])
      const hint = hints[0]
      const annotated: SavedRegionAnnotation = {
        ...region, accepted: true,
        catalogId: hint?.suggestedCatalogId ?? PART_CATALOG[0].id,
        color: hint?.suggestedColor ?? 'Altro',
        suggestedCatalogId: hint?.suggestedCatalogId ?? PART_CATALOG[0].id,
        suggestedColor: hint?.suggestedColor ?? 'Altro',
        colorConfidence: hint?.colorConfidence ?? 0,
        shapeConfidence: hint?.shapeConfidence ?? 0,
      }
      commitRegions([...regions, annotated])
      setNotice(`Aggiunto manualmente il riquadro ${id}. Controlla tipo e colore suggeriti.`)
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Non è stato possibile analizzare il riquadro manuale.')
    }
  }
  function commitRegions(next: SavedRegionAnnotation[]) {
    setRegions(next)
    if (currentScanId) void saveAnnotations(currentScanId, next).catch(() => setNotice('Non è stato possibile salvare le annotazioni in locale.'))
  }
  function toggleRegion(id: number) {
    commitRegions(regions.map(region => region.id === id ? { ...region, accepted: !region.accepted } : region))
  }
  function updateRegion(id: number, patch: Partial<SavedRegionAnnotation>) {
    commitRegions(regions.map(region => region.id === id ? { ...region, ...patch } : region))
  }
  function addSelectedRegionsToInventory() {
    const selected = regions.filter(region => region.accepted)
    if (!selected.length) return
    const grouped = new Map<string, { catalogId: string; partCode?: string; partInfo?: SavedRegionAnnotation['modelPartInfo']; color: string; quantity: number }>()
    for (const region of selected) {
      const partCode = region.modelPartCode
      const key = region.catalogId + '|' + (partCode ?? '') + '|' + region.color
      const current = grouped.get(key)
      grouped.set(key, { catalogId: region.catalogId, partCode, partInfo: region.modelPartInfo, color: region.color, quantity: (current?.quantity ?? 0) + 1 })
    }
    setParts(prev => {
      const next = [...prev]
      for (const item of grouped.values()) {
        const catalogPart = PART_CATALOG.find(part => part.id === item.catalogId) ?? PART_CATALOG[0]
        const existing = next.find(part => part.catalogId === item.catalogId && part.partCode === item.partCode && part.color === item.color)
        if (existing) {
          const index = next.findIndex(part => part.id === existing.id)
          next[index] = { ...existing, quantity: existing.quantity + item.quantity }
        } else {
          next.push({ id: crypto.randomUUID(), catalogId: item.catalogId, partCode: item.partCode, partCatalogInfo: item.partInfo, name: catalogPart.name, color: item.color, quantity: item.quantity })
        }
      }
      return next
    })
    setNotice(`Aggiunte all’inventario ${selected.length} aree etichettate. Verifica sempre che ogni area corrisponda a un singolo pezzo.`)
  }
  function exportAnnotations() {
    const selected = regions.filter(region => region.accepted)
    const payload = {
      format: 'lego-ai-builder-photo-annotations-v1',
      photoName,
      exportedAt: new Date().toISOString(),
      note: 'Le aree selezionate sono regioni fotografiche candidate, non pezzi LEGO identificati.',
      totalCandidates: regions.length,
      selectedCount: selected.length,
      regions: selected.map(({ id, left, top, width, height, area, catalogId, color, suggestedCatalogId, suggestedColor, colorConfidence, shapeConfidence, modelLabel, modelConfidence, modelAlternatives, modelPartCode, modelPartInfo }) => ({ id, left, top, width, height, area, catalogId, color, suggestedCatalogId, suggestedColor, colorConfidence, shapeConfidence, modelLabel, modelConfidence, modelAlternatives, modelPartCode, modelPartInfo })),
    }
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'lego-ai-builder-annotazioni.json'
    a.click()
    URL.revokeObjectURL(url)
    setNotice(`Esportate ${selected.length} aree selezionate in formato JSON.`)
  }
  async function exportTrainingDataset() {
    if (!currentScanId) return
    const selected = regions.filter(region => region.accepted)
    if (!selected.length) return
    setDatasetBusy(true)
    try {
      const scan = await getScan(currentScanId)
      if (!scan) throw new Error('La fotografia non è più disponibile nell’archivio locale.')
      const sourceUrl = URL.createObjectURL(scan.blob)
      try {
        const image = new Image()
        image.src = sourceUrl
        await new Promise<void>((resolve, reject) => {
          image.onload = () => resolve()
          image.onerror = () => reject(new Error('Impossibile preparare i ritagli della fotografia.'))
        })
        const files: Record<string, Uint8Array> = {}
        const annotations = []
        for (const region of selected) {
          const sx = Math.max(0, Math.floor(region.left / 100 * image.naturalWidth))
          const sy = Math.max(0, Math.floor(region.top / 100 * image.naturalHeight))
          const sw = Math.max(1, Math.min(image.naturalWidth - sx, Math.ceil(region.width / 100 * image.naturalWidth)))
          const sh = Math.max(1, Math.min(image.naturalHeight - sy, Math.ceil(region.height / 100 * image.naturalHeight)))
          const crop = document.createElement('canvas')
          const scale = Math.min(1, 512 / Math.max(sw, sh))
          crop.width = Math.max(1, Math.round(sw * scale))
          crop.height = Math.max(1, Math.round(sh * scale))
          const context = crop.getContext('2d')
          if (!context) throw new Error('Canvas non disponibile per creare il dataset.')
          context.drawImage(image, sx, sy, sw, sh, 0, 0, crop.width, crop.height)
          const cropBlob = await new Promise<Blob>((resolve, reject) => crop.toBlob(blob => blob ? resolve(blob) : reject(new Error('Creazione ritaglio non riuscita.')), 'image/jpeg', 0.9))
          const fileName = `images/scan-${currentScanId.slice(0, 8)}-area-${region.id}.jpg`
          files[fileName] = new Uint8Array(await cropBlob.arrayBuffer())
          annotations.push({
            image: fileName,
            imageWidth: crop.width,
            imageHeight: crop.height,
            regionId: region.id,
            categoryId: region.catalogId,
            categoryName: PART_CATALOG.find(part => part.id === region.catalogId)?.name ?? 'Non classificato',
            color: region.color,
            // The exported image is already cropped to this region: its object fills the crop.
            bboxNormalized: [0, 0, 1, 1],
            // Keep the original-photo coordinates separately for traceability.
            sourceBboxNormalized: [region.left / 100, region.top / 100, region.width / 100, region.height / 100],
            colorSuggestion: region.suggestedColor,
            colorHintScore: region.colorConfidence,
            shapeSuggestion: region.suggestedCatalogId,
            shapeHintScore: region.shapeConfidence,
          })
        }
        files['annotations.json'] = strToU8(JSON.stringify({
          format: 'lego-ai-builder-training-set-v2',
          createdAt: new Date().toISOString(),
          sourcePhoto: scan.name,
          imageWidth: scan.width,
          imageHeight: scan.height,
          classes: PART_CATALOG.map(part => ({ id: part.id, name: part.name, category: part.category })),
          annotations,
          note: 'Ogni file immagine è un ritaglio della singola area annotata, quindi bboxNormalized è riferito al ritaglio. sourceBboxNormalized conserva le coordinate nella foto originale. Le etichette sono state confermate o corrette manualmente dall’utente. I punteggi dei suggerimenti sono euristiche e non accuratezze di un modello ML.',
        }, null, 2))
        const archive = zipSync(files, { level: 6 })
        const blob = new Blob([archive as unknown as BlobPart], { type: 'application/zip' })
        const downloadUrl = URL.createObjectURL(blob)
        const link = document.createElement('a')
        link.href = downloadUrl
        link.download = 'lego-ai-builder-training-dataset.zip'
        link.click()
        URL.revokeObjectURL(downloadUrl)
        setNotice(`Dataset esportato: ${selected.length} ritagli etichettati e un file annotazioni. Può essere usato per preparare un futuro modello, non è ancora un modello addestrato.`)
      } finally {
        URL.revokeObjectURL(sourceUrl)
      }
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Esportazione dataset non riuscita.')
    } finally {
      setDatasetBusy(false)
    }
  }
  async function openSavedScan(id: string) {
    const scan = await getScan(id)
    if (!scan) return
    if (photo) URL.revokeObjectURL(photo)
    setPhoto(URL.createObjectURL(scan.blob)); setPhotoName(scan.name); setPhotoDimensions({ width: scan.width, height: scan.height }); setCurrentScanId(scan.id); setManualMode(false); setDraftBox(null)
    const saved = await getAnnotations(scan.id)
    setRegions(saved)
    setNotice(saved.length ? 'Foto e annotazioni recuperate dall’archivio locale.' : 'Immagine recuperata. Avvia l’analisi per individuare le aree candidate.')
  }
  async function removeSavedScan(id: string) {
    await deleteScan(id)
    if (currentScanId === id) { setCurrentScanId(null); setPhoto(null); setPhotoName(''); setPhotoDimensions(null); setRegions([]); setManualMode(false); setDraftBox(null) }
    setScans(await listScans())
    setNotice('Foto eliminata dall’archivio locale.')
  }
  function addOfficialCatalogPart(candidate: CatalogCandidate) {
    const qty = Math.max(1, Math.min(999, Number(pieceQty) || 1))
    const info: NonNullable<SavedRegionAnnotation['modelPartInfo']> = { status: 'matched', candidates: [candidate] }
    setParts(prev => {
      const existing = prev.find(part => part.partCode === candidate.partNum && part.color === pieceColor)
      if (existing) return prev.map(part => part.id === existing.id ? { ...part, quantity: part.quantity + qty, partCatalogInfo: info } : part)
      return [...prev, { id: crypto.randomUUID(), partCode: candidate.partNum, partCatalogInfo: info, name: candidate.name, color: pieceColor, quantity: qty }]
    })
    setPieceQty('1')
    setNotice(`Aggiunto ${candidate.partNum} — ${candidate.name} all’inventario.`)
  }
  function addPart() {
    const qty = Math.max(1, Math.min(999, Number(pieceQty) || 1))
    setParts(prev => {
      const catalogPart = PART_CATALOG.find(item => item.name === pieceName) ?? PART_CATALOG[0]
      const found = prev.find(p => (p.catalogId === catalogPart.id || (!p.catalogId && p.name === pieceName)) && p.color === pieceColor)
      return found ? prev.map(p => p.id === found.id ? { ...p, quantity: p.quantity + qty } : p)
        : [...prev, { id: crypto.randomUUID(), catalogId: catalogPart.id, name: pieceName, color: pieceColor, quantity: qty }]
    })
    setPieceQty('1'); setNotice('Pezzi aggiunti all’inventario locale.')
  }
  function changeQuantity(id: string, delta: number) {
    setParts(prev => prev.map(p => p.id === id ? { ...p, quantity: Math.max(0, p.quantity + delta) } : p).filter(p => p.quantity > 0))
  }
  function removePart(id: string) { setParts(prev => prev.filter(p => p.id !== id)) }
  const visibleParts = parts.filter(p => (p.name + ' ' + p.color + ' ' + (p.partCode ?? '') + ' ' + (p.partCatalogInfo?.candidates.map(item => item.name).join(' ') ?? '')).toLowerCase().includes(inventorySearch.toLowerCase()))
  function exportInventory() {
    const blob = new Blob([JSON.stringify({ version: 1, exportedAt: new Date().toISOString(), parts }, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob); const a = document.createElement('a'); a.href = url; a.download = 'lego-ai-builder-inventario.json'; a.click(); URL.revokeObjectURL(url)
  }
  return <div className="app-shell">
    <header className="topbar"><div className="brand"><div className="brand-mark">L</div><div><div className="brand-name">LEGO AI BUILDER</div><div className="brand-sub">Il tuo laboratorio creativo</div></div></div><span className="offline-pill"><i/> Locale</span></header>
    <main className="content">
      {tab === 'home' && <section className="hero">
        <div className="eyebrow">IL TUO LABORATORIO LEGO</div><h1>Da pezzi sparsi<br/><span>a nuove idee.</span></h1>
        <p>Organizza la tua collezione, prepara una scansione e trasforma i tuoi mattoncini in nuove costruzioni.</p>
        <button className="primary" onClick={() => setTab('scanner')}>Inizia una scansione <span>→</span></button>
        <div className="hero-art"><div className="brick brick-red"><b/><b/><b/><b/></div><div className="brick brick-blue"><b/><b/></div><div className="brick brick-yellow"><b/><b/><b/></div><div className="brick brick-dark"><b/><b/><b/><b/></div><div className="art-caption">COSTRUISCI SENZA LIMITI</div></div>
        <div className="stats"><div className="stat"><strong>{total}</strong><span>Pezzi registrati</span></div><div className="stat"><strong>{parts.length}</strong><span>Tipi di pezzo</span></div><div className="stat"><strong>0 €</strong><span>Budget software</span></div></div>
        <div className="section-head"><div><div className="eyebrow">IL PROSSIMO PASSO</div><h2>Continua da qui</h2></div></div>
        <div className="quick-grid"><button className="quick-card" onClick={() => setTab('scanner')}><span className="quick-icon">▣</span><b>Scansiona i pezzi</b><small>Acquisisci una fotografia</small><span className="arrow">↗</span></button><button className="quick-card" onClick={() => setTab('inventory')}><span className="quick-icon">▦</span><b>Gestisci inventario</b><small>Controlla i pezzi salvati</small><span className="arrow">↗</span></button></div>
      </section>}
      {tab === 'scanner' && <section className="page"><div className="eyebrow">ACQUISIZIONE</div><h1>Scansiona i tuoi<br/><span>mattoncini.</span></h1><p className="lead">Disponi i pezzi su una superficie piana, ben separati e con i dettagli visibili. Una sola foto per sessione.</p>
        <div className="scan-frame" style={photoDimensions ? { aspectRatio: `${photoDimensions.width} / ${photoDimensions.height}`, height: 'auto' } : undefined}>{photo ? <div className={manualMode ? "scan-image-wrap manual-draw-mode" : "scan-image-wrap"} onPointerDown={startManualBox} onPointerMove={moveManualBox} onPointerUp={finishManualBox}><img src={photo} alt="Fotografia dei mattoncini acquisita"/>{regions.map(region => <div key={region.id} className={region.accepted ? "detection-box accepted" : "detection-box rejected"} style={{ left: `${region.left}%`, top: `${region.top}%`, width: `${region.width}%`, height: `${region.height}%` }}><span>{region.id}</span></div>)}{draftBox && <div className="draft-box" style={{ left: `${draftBox.left}%`, top: `${draftBox.top}%`, width: `${draftBox.width}%`, height: `${draftBox.height}%` }}/>}</div> : <div className="scan-placeholder"><div className="camera-icon">▣</div><b>Nessuna fotografia</b><span>Scatta una foto oppure scegli un’immagine dalla libreria.</span></div>}</div>
        <input ref={inputRef} className="hidden" type="file" accept="image/*" capture="environment" onChange={e => onPhoto(e.target.files?.[0])}/>
        <button className="primary full" disabled={scanBusy} onClick={() => inputRef.current?.click()}>{scanBusy ? "Elaborazione locale…" : "Apri fotocamera / foto"} <span>→</span></button>
        {photo && <><button className={manualMode ? "secondary full active-draw" : "secondary full"} onClick={() => { setManualMode(value => !value); setDraftBox(null); setDrawOrigin(null) }}>{manualMode ? "Disegno attivo: trascina sulla foto per aggiungere un riquadro" : "Aggiungi un riquadro manualmente"}</button><div className="analysis-controls"><b>Regola l’analisi</b><label>Contrasto minimo <strong>{contrastThreshold}</strong><input type="range" min="20" max="110" step="2" value={contrastThreshold} onChange={e => setContrastThreshold(Number(e.target.value))}/><small>Più basso: rileva più aree, ma può includere ombre e rumore.</small></label><label>Dimensione minima <strong>{Math.round(minRegionSize * 10000) / 100}%</strong><input type="range" min="0.0001" max="0.003" step="0.0001" value={minRegionSize} onChange={e => setMinRegionSize(Number(e.target.value))}/><small>Aumentala per ignorare dettagli molto piccoli.</small></label></div><button className="secondary full" disabled={analysisBusy} onClick={() => void analyzeCurrentPhoto()}>{analysisBusy ? "Analisi in corso…" : "Analizza / aggiorna riquadri"}</button>{regions.length > 0 && <div className="detection-summary">
          <b>{regions.filter(region => region.accepted).length} aree selezionate su {regions.length}</b>
          <span>Controlla ogni riquadro: seleziona solo le regioni che corrispondono visivamente a un pezzo. La selezione non equivale a un’identificazione automatica.</span>
          <div className="annotation-actions"><button onClick={() => commitRegions(regions.map(region => ({ ...region, accepted: true })))}>Seleziona tutte</button><button onClick={() => commitRegions(regions.map(region => ({ ...region, accepted: false })))}>Deseleziona tutte</button><button onClick={exportAnnotations} disabled={!regions.some(region => region.accepted)}>Esporta selezionate JSON ↓</button></div>
          <div className="region-review">{regions.map(region => <div key={region.id} className={region.accepted ? "region-row selected" : "region-row"}>
            <label className="region-check"><input type="checkbox" checked={region.accepted} onChange={() => toggleRegion(region.id)}/><span><b>Area {region.id}</b><small>{Math.round(region.width)}% × {Math.round(region.height)}%</small></span></label>
            <label className="region-field">Tipo<select value={region.catalogId} onChange={e => updateRegion(region.id, { catalogId: e.target.value })}>{PART_CATALOG.map(part => <option key={part.id} value={part.id}>{part.name}</option>)}</select></label>
            <label className="region-field">Colore<select value={region.color} onChange={e => updateRegion(region.id, { color: e.target.value })}>{['Rosso','Blu','Giallo','Verde','Nero','Bianco','Grigio','Marrone','Arancione','Altro'].map(color => <option key={color}>{color}</option>)}</select></label>
            <small className="region-hint">Suggerimenti locali: {PART_CATALOG.find(part => part.id === region.suggestedCatalogId)?.name ?? 'Forma non definita'} (silhouette {region.shapeConfidence}%) · {region.suggestedColor} (colore {region.colorConfidence}%)</small>{region.modelLabel && <div className="region-hint"><b>Codice candidato AI: {region.modelLabel}</b> ({region.modelConfidence}%). È un identificativo del dataset, non una conferma ufficiale del catalogo. <button type="button" className="secondary" onClick={() => updateRegion(region.id, { modelPartCode: region.modelLabel })}>Usa questo codice</button>{region.modelPartInfo?.status === 'matched' && region.modelPartInfo.candidates[0] && <small>Catalogo Rebrickable: {region.modelPartInfo.candidates[0].name} · {region.modelPartInfo.candidates[0].category}</small>}{region.modelPartInfo?.status === 'alias_group' && <small>Il dataset raggruppa più codici: {region.modelPartInfo.candidates.map(item => `${item.partNum} — ${item.name}`).join(' / ')}. Non è possibile scegliere automaticamente un singolo codice.</small>}{region.modelPartInfo?.status === 'not_found' && <small>Nessuna corrispondenza esatta trovata nel catalogo pubblico.</small>}{region.modelPartCode && <small>Codice salvato: {region.modelPartCode}</small>}{region.modelAlternatives?.length ? <small>Alternative AI: {region.modelAlternatives.map(item => `${item.label} (${item.confidence}%)`).join(' · ')}</small> : null}</div>}
          </div>)}</div>
          <button className="primary full" onClick={addSelectedRegionsToInventory} disabled={!regions.some(region => region.accepted)}>Aggiungi aree selezionate all’inventario</button><button className="secondary full" onClick={() => void exportTrainingDataset()} disabled={datasetBusy || !regions.some(region => region.accepted)}>{datasetBusy ? "Preparazione dataset…" : "Esporta dataset per addestramento ZIP ↓"}</button>
          <button onClick={() => commitRegions([])}>Nascondi riquadri</button>
        </div>}</>}
        {photoName && <div className="file-name">Immagine: {photoName}</div>}
        <div className="notice"><b>Stato della scansione</b><p>{notice}</p></div><div className="section-head"><h2>Scansioni salvate</h2><span className="muted">{scans.length} foto</span></div>
        {scans.length > 0 ? <div className="scan-history">{scans.map(scan => <div className="scan-history-row" key={scan.id}><button className="scan-history-open" onClick={() => void openSavedScan(scan.id)}><b>{scan.name}</b><small>{new Date(scan.createdAt).toLocaleString('it-IT')} · {scan.width} × {scan.height}px</small></button><button className="remove" aria-label="Elimina scansione" onClick={() => void removeSavedScan(scan.id)}>×</button></div>)}</div> : <div className="empty">Le foto elaborate appariranno qui e resteranno sul dispositivo.</div>}
        <div className="tip"><b>Consiglio per una buona foto</b><p>Usa uno sfondo uniforme, luce diffusa e lascia spazio tra i pezzi. Evita sovrapposizioni e ombre forti.</p></div>
      </section>}
      {tab === 'inventory' && <section className="page"><div className="eyebrow">COLLEZIONE PERSONALE</div><h1>Il tuo <span>inventario.</span></h1><p className="lead">I dati sono salvati sul dispositivo. Puoi registrare manualmente i pezzi usando il primo catalogo geometrico locale.</p>
        <div className="inventory-summary"><strong>{total}</strong><span>pezzi totali</span><strong>{parts.length}</strong><span>tipologie</span></div>
        <div className="panel"><h3>Aggiungi una tipologia</h3><label>Tipo di pezzo<select value={pieceName} onChange={e => setPieceName(e.target.value)}>{PART_CATALOG.map(item => <option key={item.id} value={item.name}>{item.name} · {item.widthStuds}×{item.lengthStuds}</option>)}</select></label>
          <div className="catalog-meta">{PART_CATALOG.find(item => item.name === pieceName)?.description} · {PART_CATALOG.find(item => item.name === pieceName)?.heightPlates} plate di altezza · Catalogo iniziale: {PART_CATALOG.length} forme</div>
          <label>Colore<select value={pieceColor} onChange={e => setPieceColor(e.target.value)}>{['Rosso','Blu','Giallo','Verde','Nero','Bianco','Grigio','Marrone','Arancione','Altro'].map(c => <option key={c}>{c}</option>)}</select></label>
          <label>Quantità<input type="number" min="1" max="999" value={pieceQty} onChange={e => setPieceQty(e.target.value)}/></label><button className="primary full" onClick={addPart}>Aggiungi all’inventario +</button></div>
        <div className="panel"><h3>Catalogo Rebrickable</h3><p className="muted">Cerca tra le classi riconosciute dal modello. Le classi composte mostrano più codici: scegli manualmente il pezzo corretto prima di aggiungerlo.</p>
          {officialCatalog ? <div className="catalog-meta">{officialCatalog.classCount} classi · {officialCatalog.counts.matched} corrispondenze singole · {officialCatalog.counts.aliasGroups} gruppi ambigui · {officialCatalog.counts.notFound} senza corrispondenza</div> : <div className="catalog-meta">Catalogo in caricamento o non disponibile offline al primo accesso.</div>}
          <input className="inventory-search" aria-label="Cerca nel catalogo Rebrickable" placeholder="Cerca codice, nome o categoria…" value={officialCatalogSearch} onChange={e => setOfficialCatalogSearch(e.target.value)}/>
          {officialCatalog && <div className="part-list">{officialCatalogResults.map(([code, entry]) => <div className="part-row" key={code}><div className="part-info"><b>{code}</b><small>{entry.status === 'matched' ? 'Corrispondenza singola' : entry.status === 'alias_group' ? 'Gruppo di codici: verifica il pezzo' : 'Nessuna corrispondenza completa'}</small>{entry.candidates.map(candidate => <small key={candidate.partNum}>{candidate.partNum} · {candidate.name} · {candidate.category}</small>)}{entry.candidates.length === 0 && <small>Nome non disponibile nel catalogo.</small>}</div><div className="catalog-actions">{entry.candidates.map(candidate => <button className="secondary" key={candidate.partNum} onClick={() => addOfficialCatalogPart(candidate)}>Aggiungi {candidate.partNum}</button>)}</div></div>)}</div>}
          {officialCatalog && officialCatalogResults.length === 0 && <div className="empty">Nessun codice corrispondente alla ricerca.</div>}
          {officialCatalog && officialCatalogResults.length === 20 && <small className="muted">Mostro i primi 20 risultati: restringi la ricerca per trovare il codice desiderato.</small>}
        </div>
        <div className="section-head"><h2>Pezzi registrati</h2><span className="muted">{parts.length} voci</span></div>
        <input className="inventory-search" aria-label="Cerca nell’inventario" placeholder="Cerca per tipo o colore…" value={inventorySearch} onChange={e => setInventorySearch(e.target.value)}/>
        {parts.length > 0 && <button className="export-button" onClick={exportInventory}>Esporta inventario JSON ↓</button>}
        <div className="part-list">{visibleParts.map(p => <div className="part-row" key={p.id}><div className={`swatch ${p.color.toLowerCase()}`}/><div className="part-info"><b>{p.name}</b><small>{p.color}{p.partCode ? ` · Codice AI: ${p.partCode}` : ''}{p.partCatalogInfo?.status === 'matched' && p.partCatalogInfo.candidates[0] ? ` · ${p.partCatalogInfo.candidates[0].name}` : p.partCatalogInfo?.status === 'alias_group' ? ` · Gruppo: ${p.partCatalogInfo.candidates.map(item => item.name).join(' / ')}` : ''}</small></div><div className="quantity-control"><button aria-label={`Diminuisci ${p.name}`} onClick={() => changeQuantity(p.id, -1)}>−</button><strong>{p.quantity}</strong><button aria-label={`Aumenta ${p.name}`} onClick={() => changeQuantity(p.id, 1)}>+</button></div><button className="remove" aria-label={`Rimuovi ${p.name}`} onClick={() => removePart(p.id)}>×</button></div>)}</div>
        {visibleParts.length === 0 && <div className="empty">{parts.length === 0 ? 'Inventario vuoto. Aggiungi la prima tipologia qui sopra.' : 'Nessun pezzo corrisponde alla ricerca.'}</div>}
      </section>}
      {tab === 'builds' && <section className="page"><div className="eyebrow">MOTORE DI COSTRUZIONE</div><h1>Che cosa <span>creiamo?</span></h1><p className="lead">Qui definiremo le preferenze per le future proposte del generatore geometrico.</p>
        <div className="panel"><h3>Categoria</h3><div className="choice-grid">{['Tutte','Veicoli','Robot','Edifici','Astronavi','Oggetti'].map(c => <button key={c} className={category===c?'choice active':'choice'} onClick={() => setCategory(c)}>{c}</button>)}</div>
          <h3>Obiettivo di utilizzo</h3><p className="muted">Potrai scegliere se utilizzare più pezzi possibile oppure privilegiare un modello compatto.</p>
          <div className="notice"><b>Generazione non ancora attiva</b><p>Prima completeremo il catalogo geometrico e i controlli di connessione. Non mostriamo modelli dimostrativi spacciandoli per costruzioni realizzabili.</p></div><button className="secondary full" onClick={() => setNotice(`Preferenza salvata per la categoria: ${category}.`)}>Salva preferenza</button>
        </div></section>}
      {tab === 'library' && <section className="page"><div className="eyebrow">LE TUE CREAZIONI</div><h1>La tua <span>libreria.</span></h1><div className="empty large"><div className="empty-icon">◇</div><b>La libreria è pronta.</b><p>Quando il motore genererà modelli verificabili, potrai salvarli qui con le relative istruzioni.</p><button className="secondary" onClick={() => setTab('builds')}>Vai al generatore</button></div></section>}
    </main>
    <nav className="bottom-nav">{nav.map(n => <button key={n.id} className={tab===n.id?'nav-item active':'nav-item'} onClick={() => setTab(n.id)}><span>{n.icon}</span><small>{n.label}</small></button>)}</nav>
    <footer>LEGO AI BUILDER <span>·</span> Prototipo 1.0.0 · scansione assistita</footer>
  </div>
}
