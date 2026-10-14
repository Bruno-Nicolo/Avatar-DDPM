# Confronto visivo delle demo — 14 ottobre 2026

Documento: `output/pdf/confronto-demo-vecchia-nuova.pdf` (dalla radice del repository).
12 pagine, 12 prompt, due seed (42 e 7), 24 coppie, 48 immagini. Vecchio a sinistra, nuovo a destra. Tutti i casi e tutti i seed sono inclusi, senza selezione dei risultati.

Il vecchio modello è la demo immediatamente precedente, `conditional-stratified-512-32x32-step32000`, con descrizioni originali e vocabolario di 135 token. Il nuovo è la demo attuale, `conditional-corrected-labels-512-32x32-step32000`, con descrizioni corrette e vocabolario di 129 token. Entrambi hanno 512 immagini di training e 32.000 aggiornamenti. Non si tratta del confronto con il più vecchio modello 128/8k.

`comparison.json` registra checkpoint, SHA256 completi, prompt esatti, tokenizzazione, parole sconosciute e corrispondenza dei file. `samples.pt` conserva i tensori nativi in ordine di caso e poi di seed. Le immagini PNG sono 32×32; il PDF le ingrandisce senza smoothing. La demo e i checkpoint non sono modificati da questo confronto.

## Casi

- B01–B03: prompt brevi, incluso il testo originale segnalato dall'utente.
- L01–L03: descrizioni complete nell'ordine di training. L02 cambia la richiesta sulla barba; L03 cambia la descrizione dei capelli rispetto a L01.
- R01–R03: gli stessi 18 attributi di L01, con ordine inverso, mescolato o con capelli/barba/forma per primi. Le parole e i valori restano identici.
- V01–V03: parole fuori vocabolario. `freckles` e `violet` sono sconosciute a entrambi; `stubble` e `loose` sono conosciute dal vecchio e sconosciute al nuovo.

Il testo richiesto arriva invariato al tokenizer. Una parola sconosciuta diventa `<unk>`: la sua identità non raggiunge la rete. Nessun prompt supera la capacità di 82 token inclusi BOS/EOS. Un seed uguale usa lo stesso rumore iniziale CPU; i pesi e la tokenizzazione restano quelli di ciascun checkpoint.

## Riproduzione e controlli

Dalla radice, in una cartella di output nuova:

```sh
.venv/bin/python -m experiments.compare_demo_prompts --output data/runs/demo-comparison-reproduced
```

Per ricostruire il PDF dagli artefatti archiviati, usare un Python con ReportLab e Pillow:

```sh
python experiments/results/demo-comparison-2026-10-14/render_pdf.py
```

Controlli eseguiti: hash dei checkpoint; 48 immagini finite; corrispondenza pixel del caso B01/seed42 con le riproduzioni precedenti; permutazioni con identici attributi e conteggi di parole; assenza di OOV nei casi B/L/R e conteggi OOV espliciti nei casi V. Il PDF è stato controllato per prompt completi, ordine delle colonne e quattro immagini per pagina, poi renderizzato con Poppler e verificato visivamente.

Il controllo visivo mostra sensibilità all'ordine in entrambi i modelli e aderenza ancora insufficiente al caso breve segnalato. Questo documento permette un'ispezione diretta; non modifica le decisioni di accettazione degli esperimenti e non dimostra una superiorità complessiva di uno dei due modelli.
