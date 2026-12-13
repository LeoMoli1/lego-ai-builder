# LEGO AI Builder — percorso alternativo senza dataset ZIP

## Perché cambiamo strada

I due archivi MostWiedzy non sono un prerequisito assoluto. È disponibile un modello CLIP già fine-tuned su didascalie LEGO, pubblicato su Hugging Face con licenza MIT:

- Modello: https://huggingface.co/Armaggheddon/clip-vit-base-patch32_lego-brick
- È un modello di similarità immagine-testo: dato un ritaglio di un singolo pezzo e una lista di descrizioni, ordina le descrizioni più compatibili.
- Non individua oggetti in una foto di mucchio e non garantisce il part ID esatto.
- La scheda del modello riporta circa 0,2 miliardi di parametri: è troppo pesante per essere considerato subito il modello offline per iPhone.
- Il risultato pubblicato del 99% circa riguarda un confronto ristretto tra una didascalia corretta e due descrizioni casuali; non è una misura di accuratezza generale sul riconoscimento LEGO.

## Notebook

Aprire `LEGO_AI_Builder_ZeroShot_Colab.ipynb` in Colab. Il notebook scarica automaticamente il modello da Hugging Face, accetta foto di singoli pezzi e restituisce le cinque descrizioni candidate più simili. Non richiede i due ZIP MostWiedzy né un account Kaggle.

## Roadmap corretta

1. Verificare il modello su fotografie reali di singoli pezzi.
2. Creare un test set etichettato e misurare top-1/top-5 accuracy.
3. Usare le correzioni dell'app per costruire un dataset proprietario di crop etichettati.
4. Addestrare un modello compatto per le categorie più frequenti.
5. Esportare e verificare ONNX/compatibilità Safari iOS prima di dichiarare completata l'integrazione.

Il modello CLIP è un prototipo di classificazione semantica, non sostituisce il detector di oggetti e non va presentato come già integrato nell'app.
