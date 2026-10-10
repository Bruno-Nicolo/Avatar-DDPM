# Esempi della demo

`demo-examples.png` raccoglie 36 output reali del comando `avatar_diffusion.demo` in una sola pagina: nove prompt per quattro seed (42, 43, 44, 45). Tutti i risultati sono inclusi, senza selezione estetica. Le immagini originali sono 32×32 pixel; la tavola le ingrandisce cinque volte con nearest-neighbor.

La prima riga usa la terza caption salvata in `sample-prompts.json` del checkpoint della demo. Le righe 02–07 sostituiscono una sola frase della caption completa. Le righe 08–09 confrontano un prompt breve con lo stesso prompt più due parole assenti dal vocabolario: `astronaut` e `nebula`, entrambe codificate come `<unk>`. Questo confronto non dimostra comprensione di quei concetti.

Il seed fissa il rumore iniziale e la sequenza di rumore dei passi di campionamento. Una modifica del prompt rigenera l'intera immagine: non modifica localmente i pixel della prima riga. Il testo passa attraverso l'encoder Transformer e condiziona la U-Net tramite cross-attention durante i 100 passi di diffusione inversa.

Il checkpoint resta `checkpoints/conditional-pilot-128-32x32-step8000/checkpoint.pt`. La tavola è un'ispezione qualitativa di esempi predefiniti, non una nuova valutazione statistica o un cambiamento della decisione di promozione del modello.

`samples.json` conserva prompt esatti, seed, comandi, percorsi degli output e SHA-256 del checkpoint. `generate.py` invoca il comando della demo separatamente per ogni cella e compone la pagina con Pillow. Per rigenerare la pagina dagli output salvati:

```sh
.venv/bin/python experiments/results/demo-examples/generate.py
```

Rimuovendo `samples.json` si ripetono tutte le generazioni. I 36 output originali sono inclusi nella sottocartella `samples/`. Il comando della demo salva inoltre una copia in `data/runs/demo/`.
