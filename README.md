# LEGO AI Builder

Applicazione iPhone-first per catalogare mattoncini LEGO e, nelle fasi successive, generare costruzioni MOC con istruzioni.

## Stato attuale — 0.1.0

Questa prima base include interfaccia responsive, acquisizione fotografica, inventario manuale locale, preferenze di categoria e struttura PWA. Il riconoscimento automatico e la generazione geometrica non sono ancora implementati: l'app li dichiara esplicitamente come funzioni in sviluppo.

## Avvio locale

Requisiti: Node.js 20.19+ o 22.12+.

```bash
npm install
npm run dev
npm run build
```

## Roadmap

1. Catalogo geometrico dei pezzi.
2. Segmentazione fotografica con revisione manuale.
3. Inventario con coordinate e maschere.
4. Generatore vincolato e controllo delle connessioni.
5. Viewer 3D e istruzioni automatiche.
6. Localizzatore dei pezzi nella foto.
7. Test offline e ottimizzazione iPhone.

Il progetto privilegia elaborazione locale e dipendenze open-source per mantenere il costo di utilizzo a zero. Eventuali servizi gratuiti possono avere limiti del fornitore.
