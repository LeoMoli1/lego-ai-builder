# LEGO AI Builder

Applicazione iPhone-first per catalogare mattoncini LEGO e, nelle fasi successive, generare costruzioni MOC con istruzioni.

## Stato attuale — 1.0.0

La versione include interfaccia responsive, acquisizione fotografica, ridimensionamento e conversione JPEG sul dispositivo, analisi preliminare locale delle aree in primo piano con soglia di contrasto e dimensione minima regolabili, riquadri sovrapposti con selezione e revisione manuale, disegno manuale di riquadri sulla fotografia, suggerimenti euristici di colore e forma, modifica manuale del tipo e colore, salvataggio delle etichette in IndexedDB, aggiunta delle aree confermate all’inventario ed esportazione ZIP di ritagli etichettati con metadati per preparare un dataset, archivio persistente delle scansioni in IndexedDB, inventario locale con ricerca, quantità modificabili ed esportazione JSON, oltre a un primo catalogo geometrico locale di 15 profili generici. Le immagini non vengono inviate a un server. Il catalogo descrive dimensioni in stud e plate, ma non è ancora un database completo di codici LEGO ufficiali. L’analisi delle aree usa una soglia di contrasto rispetto allo sfondo, regolabile dall’utente insieme alla dimensione minima delle regioni. I suggerimenti di colore derivano dal colore medio dei pixel e quelli di forma dal rapporto d’aspetto del riquadro: non sono un modello di intelligenza artificiale e possono essere errati. Le etichette definitive richiedono conferma manuale. L’app non dispone ancora di un modello ML addestrato per il riconoscimento automatico dei mattoncini: pezzi a contatto possono essere rilevati come un’unica regione e ombre/sfondi non uniformi possono produrre falsi risultati. Il riconoscimento automatico dei tipi di pezzo tramite modello ML e la generazione geometrica non sono ancora implementati. Il dataset ZIP esportato è un primo strumento per raccogliere esempi etichettati e addestrare/valutare un modello in una fase successiva.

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
2. Integrare un modello on-device addestrato e validato su foto reali, poi misurare precisione e richiamo su iPhone. Il modello non è incluso in questa versione: il progetto non dispone ancora di pesi addestrati e validati.
3. Inventario con coordinate e maschere.
4. Generatore vincolato e controllo delle connessioni.
5. Viewer 3D e istruzioni automatiche.
6. Localizzatore dei pezzi nella foto.
7. Test offline e ottimizzazione iPhone.

Il progetto privilegia elaborazione locale e dipendenze open-source per mantenere il costo di utilizzo a zero. Eventuali servizi gratuiti possono avere limiti del fornitore.

