# Pubblicazione su GitHub Pages

1. Apri Settings → Pages nel repository.
2. Imposta la sorgente su GitHub Actions.
3. Il workflow `.github/workflows/deploy.yml` esegue build e deploy a ogni push su main.
4. Quando il deploy termina, apri l'URL pubblicato con Safari su iPhone.
5. Usa Condividi → Aggiungi alla schermata Home.

La build usa npm install perché il lockfile sarà generato e committato in uno step successivo.
