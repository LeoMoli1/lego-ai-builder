# LEGO AI Builder

Applicazione web iPhone-first per fotografare mattoncini LEGO, creare un inventario e preparare in futuro la generazione di costruzioni MOC con istruzioni.

## Stato del reparto AI — 14 dicembre 2026

Il reparto AI contiene due modelli con compiti distinti:

1. **Rilevatore multi-pezzo**: individua regioni della fotografia che contengono pezzi LEGO.
2. **Classificatore fotografico**: propone il codice/classe più probabile per il ritaglio di ciascuna regione.

L'identificazione è assistita: le predizioni sono suggerimenti da controllare, non conferme automatiche. I pezzi non vengono inseriti nell'inventario senza un'azione dell'utente.

## Rilevatore multi-pezzo

- Dataset: fotografie annotate pubbliche Most Wiedzy, DOI [10.34808/anq4-rn44](https://doi.org/10.34808/anq4-rn44).
- Architettura: Faster R-CNN MobileNetV3 Large FPN, una classe (`lego_piece`).
- Test separato: 180 immagini.
- Precision: **89,35%**; recall: **94,86%**; F1: **92,03%**.
- Soglie di valutazione: confidence 0,5 e IoU 0,5.
- Export ONNX e smoke test ONNX Runtime CPU/WASM: superati.

Queste metriche descrivono il rilevamento delle regioni, non l'identificazione del codice del pezzo e non sono COCO mAP. Il detector restituisce al massimo 20 regioni.

## Classificatore fotografico

- Dataset: Most Wiedzy, *Images of LEGO bricks*, DOI [10.34808/arsb-4268](https://doi.org/10.34808/arsb-4268).
- Architettura: MobileNetV3-Small con inizializzazione ImageNet.
- Classi: **431**.
- Split: 22.002 immagini train, 2.678 validation, 2.907 test.
- Limite di preparazione: massimo 80 immagini per classe, minimo 3, seed 42.
- Metriche sul test: **90,30% top-1**, **98,97% top-5**, **90,11% macro F1**, **90,30% macro recall**.
- Latenza media del solo modello sul runner CPU usato per la valutazione: **3,91 ms/immagine**. Non include decodifica/preprocessing e non rappresenta una misura su iPhone.
- Export ONNX: grafo valido; accordo top-1 PyTorch/ONNX **100% su 16 immagini di controllo**, errore assoluto massimo dei logit **4,0054 × 10⁻⁵**.

### Limiti statistici da tenere presenti

Lo split è stato controllato per duplicati esatti e leakage tra i set. Non è stato completato un audit di immagini quasi identiche o di fotografie provenienti dalla stessa sessione di acquisizione. Le metriche sono quindi riferite al test set preparato e non garantiscono la stessa accuratezza su fotografie indipendenti scattate con qualsiasi iPhone, illuminazione, sfondo o disposizione dei pezzi.

La latenza riportata è misurata sul runner di training, non su Safari iOS. Non sono ancora disponibili misure di memoria, autonomia o tempi di inferenza su un iPhone fisico.

## Catalogo e inventario

Durante la build viene scaricato il catalogo pubblico Rebrickable e viene generato un file ridotto alle 431 classi del modello.

- 431 classi elaborate.
- 412 corrispondenze singole.
- 14 gruppi ambigui (più codici candidati per la stessa classe fotografica).
- 5 classi senza corrispondenza completa.

Rebrickable è una fonte/catalogo di terze parti, non un catalogo ufficiale LEGO. Nei gruppi ambigui l'app mostra i candidati e lascia la scelta all'utente. Il codice della classe del dataset non viene presentato come prova certa di un singolo Design ID/Element ID.

Il controllo automatico `ml/validate_part_catalog.py` verifica che il catalogo copra esattamente le classi del modello, che gli stati e i candidati siano coerenti e che i conteggi tornino. Il deploy si interrompe se il controllo fallisce.

## Flusso dello scanner

1. L'utente acquisisce una foto dalla fotocamera o seleziona un'immagine.
2. La foto viene ridimensionata e salvata localmente.
3. Il detector ONNX individua le regioni candidate.
4. Il classificatore ONNX analizza fino a 12 regioni e restituisce le prime cinque classi suggerite.
5. Il catalogo associa, quando possibile, nome e categoria Rebrickable ai candidati.
6. L'utente controlla e corregge le regioni prima di aggiungerle all'inventario.

La stima di colore e le euristiche di forma sono separate dal classificatore fotografico e non devono essere interpretate come risultati del modello.

## Test, pubblicazione e offline

- Type-check e build PWA in GitHub Actions: superati.
- Smoke test ONNX Runtime WASM per classificatore e detector: superati.
- Validazione automatica dell'integrità del catalogo: superata.
- Deploy GitHub Pages del commit `cf6e9af`: completato.
- Test fisico su iPhone/Safari: **non ancora eseguito**.
- Il service worker memorizza le risorse same-origin nella cache dopo il primo caricamento online. La reale disponibilità offline e il caricamento dei modelli grandi devono ancora essere verificati sul dispositivo.

Lo smoke test WASM verifica caricamento ed esecuzione dei grafi e la forma degli output; non misura la qualità delle predizioni su fotografie reali né sostituisce un test end-to-end su iPhone.

## Dati e attribuzione

- Boiński, T. M., *Images of LEGO bricks*, Most Wiedzy, DOI [10.34808/arsb-4268](https://doi.org/10.34808/arsb-4268). Il record del dataset indica la licenza CC BY 4.0: conservare attribuzione e riferimento alla licenza.
- Dataset annotato per il detector: Most Wiedzy, DOI [10.34808/anq4-rn44](https://doi.org/10.34808/anq4-rn44). Verificare sempre le condizioni del record originale prima di redistribuire dati derivati.
- Catalogo dei pezzi: [Rebrickable](https://rebrickable.com/), fonte di terze parti.

## Avvio locale

Requisiti: Node.js 20.19+ o 22.12+.

```bash
npm install
npm run dev
npm run build
```

## Lavoro ancora necessario per dichiarare il riconoscimento pronto

1. Test end-to-end con fotografie indipendenti, diverse da quelle del dataset, su iPhone Safari.
2. Misura di RAM, tempo totale di scansione e comportamento termico sul dispositivo.
3. Verifica pratica dell'uso offline dopo il primo caricamento online.
4. Audit di duplicati quasi identici/sessioni fotografiche nel dataset di classificazione.
5. Miglioramento del rilevamento di pezzi sovrapposti o a contatto e gestione calibrata dei casi incerti.

Il progetto privilegia elaborazione locale e dipendenze open-source per mantenere il costo di utilizzo a zero. Non vengono richieste fotografie personali per l'addestramento automatico.
