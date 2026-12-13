# Piano di riconoscimento senza fotografie dell'utente

## Obiettivo

Proseguire lo sviluppo senza chiedere all'utente di caricare fotografie, preparare archivi o annotare manualmente immagini. Le immagini per lo sviluppo devono provenire esclusivamente da dataset pubblici con licenza verificata oppure da risorse sintetiche.

## Scelta privacy: non inviare automaticamente foto a Brickognize

Brickognize offre un'API di riconoscimento LEGO (POST /predict/parts/), ma i Termini di servizio pubblicati dal provider dichiarano che i contenuti caricati possono essere usati, conservati, modificati, distribuiti e impiegati per addestrare modelli, con una licenza ampia, perpetua e irrevocabile. Per questo progetto non invieremo automaticamente fotografie dell'utente a tale servizio e non lo imposteremo come backend predefinito.

Riferimenti:
- API: https://api.brickognize.com/docs
- Termini: https://brickognize.com/terms-of-service/

## Risorsa pubblica per addestramento

Dataset candidato: https://huggingface.co/datasets/pvrancx/legobricks

La scheda dichiara:
- 400.000 immagini sintetiche renderizzate;
- 1.000 classi/part ID dichiarate nella descrizione;
- circa 400 immagini per classe;
- dimensione totale indicata: 13,2 GB;
- licenza Apache-2.0.

Nota: il visualizzatore della pagina mostra anche un conteggio di 216 etichette; prima del training bisogna interrogare le feature reali del dataset e verificare la corrispondenza tra label e part ID. Non assumere che il numero di classi sia 1.000 senza audit.

## Strategia tecnica

1. Recuperare automaticamente il dataset pubblico via Hugging Face Datasets, senza download manuali da parte dell'utente.
2. Ispezionare schema, classi, dimensioni e licenza effettiva dei file.
3. Creare un sottoinsieme deterministico e bilanciato per una baseline iniziale, mantenendo separati train/validation/test.
4. Addestrare un classificatore compatto con transfer learning; le immagini sintetiche servono a una prima baseline, non provano la generalizzazione alle fotografie reali.
5. Valutare top-1/top-5, macro-F1, metriche per classe e matrice di confusione su un test set separato.
6. Esportare ONNX e misurare dimensioni, memoria e latenza.
7. Integrare l'inferenza nel browser solo dopo avere verificato che il modello e il runtime funzionino su Safari iOS.
8. Non dichiarare riconoscimento multi-pezzo: per questo serve un detector addestrato su immagini con bounding box.

## Vincoli reali

- Il dataset è grande (13,2 GB dichiarati). Lo streaming riduce il download iniziale, ma non elimina il costo di lettura e decodifica.
- GitHub Actions standard non fornisce GPU. Un training CPU è possibile solo su un sottoinsieme contenuto e può essere lento.
- Non è possibile avviare o controllare una sessione Colab dell'utente da questo repository.
- Finché non vengono eseguiti training, test e prove reali su iPhone, non esistono metriche né un modello mobile validato.

## Criterio di completamento

Il modello sarà considerato pronto solo quando saranno disponibili checkpoint reali, report di test riproducibili, esportazione ONNX verificata e misure su un iPhone/Safari. La sola presenza di uno script o di un notebook non equivale a un modello addestrato.
