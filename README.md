# LEGO AI Builder

Applicazione iPhone-first per catalogare mattoncini LEGO e, nelle fasi successive, generare costruzioni MOC con istruzioni.

## Stato attuale — baseline AI in sviluppo

L'app include interfaccia responsive, acquisizione fotografica, archivio locale in IndexedDB, inventario, analisi preliminare delle aree e revisione manuale. È stata aggiunta una prima pipeline di classificazione MobileNetV3-Small e un modulo di inferenza on-device tramite ONNX Runtime Web (backend WASM, adatto come prima strada per Safari iOS). Lo scanner può mostrare le previsioni del classificatore per un massimo di 12 aree candidate; le previsioni sono suggerimenti e non vengono inserite automaticamente nell'inventario.

### Baseline ML verificata

- Dataset: `pvrancx/legobricks`, campione di render sintetici.
- Classi effettivamente raccolte: 129.
- Test: 258 immagini sintetiche.
- Top-1: 33,72%; Top-5: 65,12%; macro F1: 29,52%.
- ONNX: grafo valido; accordo delle predizioni PyTorch/ONNX 100% su 16 immagini, errore assoluto massimo dei logit 0,000113.
- Latenza misurata sul runner CPU: circa 5,26 ms per immagine, esclusi preprocessing e browser.

Questi numeri descrivono soltanto una baseline su render sintetici e non stimano la precisione sulle fotografie reali o su iPhone. Lo split è a livello di immagine e potrebbe contenere viste correlate dello stesso modello 3D in più split. Il modello non è ancora validato su fotografie reali.

### Cosa resta da completare

Il dataset scientifico di Most Wiedzy individuato contiene fotografie reali e render per 431 classi; è stata verificata la risoluzione dei DOI e l'esistenza di endpoint di download. Prima di addestrare e distribuire un secondo modello vanno controllati i termini specifici del dataset e verificato l'archivio scaricato. Il rilevamento multi-pezzo basato su un detector dedicato non è ancora addestrato: la segmentazione attuale è euristica e può unire pezzi a contatto o confondere ombre e sfondo. Il funzionamento fisico su iPhone/Safari non è certificato: la build web è verificata in CI, ma serve un test sul dispositivo reale per misurare latenza, memoria e uso offline.

## Acquisizione fotografica

Per risultati migliori, fotografa pochi pezzi alla volta su uno sfondo uniforme e opaco, con luce diffusa. Mantieni i pezzi separati e inquadrati dall’alto; se un elemento non viene delimitato correttamente, attiva il disegno manuale del riquadro e correggi tipo e colore prima di inserirlo nell’inventario. I suggerimenti automatici attuali sono euristiche e non sostituiscono la verifica visiva.

## Avvio locale

Requisiti: Node.js 20.19+ o 22.12+.

```bash
npm install
npm run dev
npm run build
```

## Roadmap

1. Catalogo geometrico dei pezzi.
2. Addestrare e valutare un classificatore su fotografie reali indipendenti, dopo aver verificato i termini del dataset.
3. Inventario con coordinate e maschere.
4. Generatore vincolato e controllo delle connessioni.
5. Viewer 3D e istruzioni automatiche.
6. Addestrare e integrare un detector multi-pezzo con bounding box e metriche su foto reali.
7. Test offline e misure di prestazioni su iPhone/Safari fisico.

Il progetto privilegia elaborazione locale e dipendenze open-source per mantenere il costo di utilizzo a zero. Eventuali servizi gratuiti possono avere limiti del fornitore.

