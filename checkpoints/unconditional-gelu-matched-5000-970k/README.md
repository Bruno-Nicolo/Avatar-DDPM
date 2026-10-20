# Baseline incondizionata GELU del modello finale

Checkpoint: `checkpoint.pt`, SHA256
`96bc3094c45bf1ad9cc388236b94fabcfecd578612c47f6810fad89d6ed9b6d4`.

U-Net283.075 parametri, RGB32x32, coordinate x/y,100 passi DDPM e loss MSE.
Inizializzazione casuale, nessun testo, cross-attention o loss sugli attributi.
Stesse5.000 immagini del modello condizionato e970.000 presentazioni/60.722
aggiornamenti; learning rate, reset AdamW e campionamento delle fasi allineati.
Gli attributi servono solo a riprodurre il campionamento nelle ultime due fasi.

Training CPU4 thread:6.449,92 secondi di aggiornamenti e caricamento batch;
picco RSS499,47MiB, MSE finale di validazione0,00803567.

Sul pannello comune512: KID completo0,02495264 (baseline) contro0,02163903
(condizionato). Differenza condizionato-baseline -0,00331361,
IC95 bootstrap[-0,00732053;0,00066065]. Il valore puntuale è favorevole al
modello condizionato, ma la differenza non è conclusiva sul campione.
Il confronto riguarda il condizionamento complessivo, senza isolare il testo
dalla supervisione semantica o replicare gli addestramenti su più inizializzazioni.

RMSE tra seed incondizionati0,171783. Benchmark16 immagini in processi nuovi:
0,211757s/immagine baseline contro0,218284 condizionato; picco RSS280,56MiB
contro274,42MiB. RSS include caricamento e warm-up; il tempo li esclude.

La demo rimane sul modello condizionato esplicitamente selezionato. Le evidenze
precedenti SiLU e le decisioni storiche non sono modificate.

`protocol.json` e `training-metrics.json` descrivono le fasi; `frozen-runtime.zip`
contiene il runtime esatto. Il checkpoint usa il formato sperimentale del driver
`report/scripts/run_gelu_baseline.py`, con ottimizzatore, RNG e cursore; non è
un checkpoint format3 del trainer di produzione. Riproduzione dal repository:

    .venv/bin/python report/scripts/run_gelu_baseline.py
    .venv/bin/python report/scripts/evaluate_gelu_baseline.py

I checkpoint delle singole fasi rimangono in
`data/runs/gelu-unconditional-matched/`; le evidenze complete sono in
`report/evidence/gelu-baseline/`.
