# LEGO AI Builder

Applicazione iPhone-first per catalogare mattoncini LEGO e, nelle fasi successive, generare costruzioni MOC con istruzioni.

## Stato attuale — 0.4.0

La versione include interfaccia responsive, acquisizione fotografica, ridimensionamento e conversione JPEG sul dispositivo, archivio persistente delle scansioni in IndexedDB, inventario locale con ricerca, quantità modificabili ed esportazione JSON, oltre a un primo catalogo geometrico locale di 15 profili generici. Le immagini non vengono inviate a un server. Il catalogo descrive dimensioni in stud e plate, ma non è ancora un database completo di codici LEGO ufficiali. Il riconoscimento automatico da immagini e la generazione geometrica non sono ancora implementati.

## Avvio locale

Requisiti: Node.js 20.19+ o 22.12+.

```bash
npm install
npm run dev
npm run build
```

## Roadmap

1. Catalogo geometrico dei pezzi.
2. Segmentazione fotografica con revisione manuale (prossimo passo).
3. Inventario con coordinate e maschere.
4. Generatore vincolato e controllo delle connessioni.
5. Viewer 3D e istruzioni automatiche.
6. Localizzatore dei pezzi nella foto.
7. Test offline e ottimizzazione iPhone.

Il progetto privilegia elaborazione locale e dipendenze open-source per mantenere il costo di utilizzo a zero. Eventuali servizi gratuiti possono avere limiti del fornitore.

