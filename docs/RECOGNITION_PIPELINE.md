# Piano tecnico: riconoscimento fotografico LEGO

> **Stato aggiornato (14 dicembre 2026):** il detector multi-pezzo e il classificatore su 431 classi sono addestrati, esportati e pubblicati. Il classificatore ha ottenuto 90,30% top-1 e 98,97% top-5 sul test set preparato; il detector ha F1 92,03% sul proprio test. Queste metriche non dimostrano ancora prestazioni su fotografie indipendenti scattate con iPhone: manca un audit completo delle quasi-duplicazioni/sessioni di acquisizione e il test fisico su Safari iOS. Il catalogo Rebrickable è integrato con gestione esplicita delle ambiguità. Vedi il README per risultati e limiti correnti.

## Obiettivo

Passare dalla scansione assistita a un riconoscimento automatico affidabile, mantenendo l'elaborazione sul dispositivo quando le prestazioni lo consentono e senza introdurre servizi a pagamento obbligatori.

Il problema viene diviso in due compiti distinti:

1. **Detection**: trovare ogni pezzo nella foto e restituire un riquadro per ciascun oggetto.
2. **Classificazione**: assegnare al ritaglio del singolo pezzo un codice/categoria del catalogo, oppure dichiarare che il risultato è incerto.

Il colore va stimato separatamente dalla forma: il colore LEGO non deve essere usato come scorciatoia per identificare il codice del pezzo.

## Dataset pubblici da valutare

La risorsa scientifica *Photos and rendered images of LEGO bricks* (Boiński, 2023) documenta cinque dataset pubblici con circa 155.000 fotografie reali e 1,5 milioni di render sintetici. Tra i sottoinsiemi descritti:

- **Tagged images with LEGO bricks**: 2.933 foto reali e 2.908 render, con bounding box; utile come punto di partenza per il rilevamento.
- **Tagged images with LEGO bricks part 2**: 15.608 foto reali con annotazioni automatiche; richiede controllo della qualità delle etichette.
- **Images of LEGO bricks**: 77.535 ritagli fotografici di singoli pezzi; utile per la classificazione, dopo controllo di eventuali ritagli errati.
- **LEGO bricks for training classification network**: 431 classi, con 52.597 foto e 567.481 render; utile per pre-addestramento e classificazione.

Fonte: https://doi.org/10.1038/s41597-023-02682-2

L'articolo è pubblicato con licenza Creative Commons Attribution 4.0. Prima di redistribuire immagini o pesi derivati, verificare le eventuali eccezioni indicate per singoli materiali di terze parti e conservare attribuzione, collegamento alla licenza e indicazione delle modifiche.

## Strategia di training

1. Recuperare e verificare licenza, struttura e annotazioni dei dataset originali.
2. Mappare gli identificativi delle classi al catalogo interno; non presumere che nomi o ID di fonti diverse coincidano.
3. Addestrare un detector leggero su immagini reali e render.
4. Addestrare/valutare il classificatore sui ritagli dei pezzi; mantenere una classe di rifiuto/risultato incerto.
5. Separare train, validation e test per fotografia originale, non per ritaglio, per evitare che immagini quasi identiche finiscano in insiemi diversi.
6. Tenere un test finale composto esclusivamente da foto reali non viste in training.
7. Misurare precision, recall, mAP per il detector, accuratezza top-1/top-5 e matrice di confusione per il classificatore, oltre a tempo di inferenza e memoria su iPhone.
8. Integrare il modello nel client solo dopo aver verificato dimensioni, licenza, compatibilità Safari iOS, funzionamento offline e prestazioni reali.

I render aumentano la varietà disponibile, ma non sostituiscono il test su fotografie reali. I pezzi sovrapposti, parzialmente nascosti o molto simili devono essere inclusi nella valutazione.

## Formato del dataset esportato dall'app

L'app salva ritagli JPEG con annotations.json. Ogni riquadro esportato viene ritagliato dalla foto originale: perciò bboxNormalized è riferito al ritaglio e vale [0, 0, 1, 1]. Le coordinate nella fotografia di origine sono conservate separatamente in sourceBboxNormalized.

Le etichette esportate sono confermate o corrette manualmente. I punteggi euristici attuali non sono metriche di un modello ML e non devono essere usati come tali.

## Criteri per dichiarare il riconoscimento pronto

Il riconoscimento non sarà considerato completo finché non esisteranno:

- un modello addestrato e versionato;
- una licenza verificata per pesi e dati;
- risultati riproducibili su un test set reale separato;
- una soglia di confidenza che consenta di non indovinare quando il modello è incerto;
- prove su iPhone Safari, online e offline;
- un flusso di correzione manuale che possa alimentare nuovi dati senza sovrascrivere le etichette originali.

Fino ad allora l'app deve continuare a descrivere il proprio comportamento come **scansione assistita**, non come riconoscimento AI automatico.
