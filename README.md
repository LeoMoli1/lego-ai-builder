# LEGO AI Builder

Applicazione web iPhone-first per fotografare mattoncini LEGO, creare un inventario e, nelle fasi successive, generare costruzioni MOC con istruzioni.

## Stato del reparto AI — 14 dicembre 2026

Il reparto AI comprende ora due modelli distinti, con compiti separati:

1. **Rilevatore multi-pezzo** — trova le posizioni dei mattoncini nella fotografia.
2. **Classificatore** — prova a identificare il codice del singolo pezzo ritagliato.

Il rilevatore è addestrato, esportato in ONNX, integrato nello scanner e incluso nella build pubblicata su GitHub Pages. Il classificatore è ancora in addestramento su fotografie reali: non sono ancora disponibili metriche definitive per questa versione.

### Rilevatore multi-pezzo — verificato

- Dataset: fotografie annotate pubbliche, DOI Most Wiedzy `10.34808/anq4-rn44`.
- Architettura: Faster R-CNN MobileNetV3 Large FPN, una classe (`lego_piece`).
- Test separato: 180 immagini.
- Precisione: **89,35%**.
- Recall: **94,86%**.
- F1: **92,03%**.
- Soglie: confidence 0,5 e IoU 0,5.
- Export ONNX: completato; test di esecuzione ONNX Runtime CPU e WASM superati.
- Modello integrato nel flusso di scansione; se non è disponibile o non trova aree, resta attiva la segmentazione locale di riserva.

Queste metriche descrivono il rilevamento della presenza e posizione di un mattoncino. Non sono COCO mAP e non identificano il codice del pezzo.

### Classificatore — in addestramento

- Dataset fotografico pubblico: Most Wiedzy, DOI `10.34808/arsb-4268`.
- Preparazione dei dati e controllo delle duplicazioni esatte tra train/validation/test: superati.
- Architettura: MobileNetV3-Small con inizializzazione ImageNet.
- Addestramento, valutazione su test separato ed export ONNX: in corso.
- Nessuna foto personale è necessaria: dataset e addestramento vengono gestiti automaticamente da GitHub Actions.

Il controllo anti-leakage verifica duplicati esatti; non esclude immagini quasi identiche o scatti correlati della stessa sessione. Le metriche finali andranno quindi interpretate con questa limitazione.

### Baseline sintetica precedente

- Dataset: `pvrancx/legobricks`, campione di render sintetici.
- Classi effettivamente raccolte: 129.
- Test: 258 immagini sintetiche.
- Top-1: 33,72%; Top-5: 65,12%; macro F1: 29,52%.
- ONNX: grafo valido; accordo PyTorch/ONNX 100% su 16 immagini, errore assoluto massimo dei logit 0,000113.
- Latenza runner CPU: circa 5,26 ms per immagine, esclusi preprocessing e browser.

La baseline sintetica non stima la precisione sulle fotografie reali.

## Scanner fotografico

Il flusso attuale è:

1. acquisizione e salvataggio locale della foto;
2. rilevamento delle aree con il detector ONNX;
3. ritaglio delle aree e classificazione dei pezzi con il classificatore ONNX, quando disponibile;
4. suggerimenti locali di colore;
5. verifica manuale prima di aggiungere pezzi all'inventario.

Le previsioni restano suggerimenti: non vengono considerate certe né inserite automaticamente nell'inventario. Il classificatore elabora al massimo 12 aree per contenere il carico su iPhone.

## Test e limiti

- Build PWA e type-check in GitHub Actions: superati.
- Smoke test ONNX Runtime WASM per il detector e per il classificatore sintetico: superati.
- Pubblicazione GitHub Pages con entrambi i modelli: completata.
- Test su iPhone fisico/Safari: ancora da eseguire.
- Offline: le risorse vengono memorizzate nella cache dopo il primo caricamento online; il comportamento offline va verificato sul dispositivo.
- La qualità delle foto, l'illuminazione, la separazione dei pezzi e le viste non presenti nei dataset possono influire sui risultati.

## Dati e attribuzione

Le fotografie del dataset `Images of LEGO bricks` sono distribuite secondo la licenza indicata nel record Most Wiedzy (CC BY 4.0). Attribuzione: Boiński, T. M., *Images of LEGO bricks*, Most Wiedzy, DOI `10.34808/arsb-4268`. Per il dataset annotato del detector: Most Wiedzy, DOI `10.34808/anq4-rn44`. Il dataset sintetico `pvrancx/legobricks` dichiara licenza Apache-2.0.

## Avvio locale

Requisiti: Node.js 20.19+ o 22.12+.

```bash
npm install
npm run dev
npm run build
```

## Prossimi traguardi AI

1. Completare addestramento, valutazione ed export del classificatore su fotografie reali.
2. Verificare che il classificatore reale sia compatibile con ONNX Runtime WASM e pubblicarlo.
3. Misurare qualità, memoria e tempi sul dispositivo iPhone/Safari.
4. Verificare l'uso offline dopo il primo caricamento.
5. Migliorare la separazione dei pezzi che si toccano e la gestione di fotografie affollate.

Il progetto privilegia elaborazione locale e dipendenze open-source per mantenere il costo di utilizzo a zero. Eventuali servizi gratuiti possono avere limiti del fornitore.
