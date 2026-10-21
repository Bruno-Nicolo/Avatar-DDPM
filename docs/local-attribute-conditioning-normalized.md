> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Correzione dell'apprendimento dei classificatori

**Esito: apprendimento corretto, qualificazione completa ancora fallita.**
Entrambi i classificatori hanno terminato60 epoche. Passano colore del viso,
acconciatura, colore dei capelli e barba/baffi. La forma raggiunge81,53% in
entrambi; gli occhiali85,76%/84,42%, con macro recall74,96%/73,93%.
Nessun generatore è stato avviato. Il tentativo completo è conservato in
`data/runs/local-attribute-conditioning-normalized/frozen-normalized-attempt.zip`.
Il runner ora esegue la [prova con classificatori sul train completo](local-attribute-conditioning-full-teachers.md);
i comandi sottostanti descrivono questo tentativo storico.

Il tentativo precedente non apprendeva bene neppure il training set: teacher
27,3% sulla forma e36,4% sugli occhiali. I pesi, i sorgenti e gli esiti falliti
rimangono nell'archivio `data/runs/local-attribute-conditioning-spatial/frozen-spatial-attempt.zip`.

## Prova controllata

`experiments/diagnose_semantic_learning.py` confronta quattro varianti, cambiando
una variabile alla volta: architettura fallita, aggiunta di BatchNorm, learning
rate10 volte maggiore, rimozione del Dropout. Tutte usano gli stessi512 esempi
di train, seed,40 epoche, batch64 e loss; altri256 esempi di train misurano la
generalizzazione interna. Non vengono usati test, OOD o validation.

Sul sottoinsieme di fit, aggiungere BatchNorm porta la forma49,61%→99,22%,
barba53,12%→97,27% e occhiali55,86%→94,34% dopo ricalibrazione train-only.
Cambiare solo learning rate o Dropout è meno efficace. L'evidenza dimostra una
difficoltà nell'ottimizzazione, non ancora la qualificazione su validation.
Report e pesi diagnostici: `data/runs/semantic-learning-diagnosis/`.

Il controllo rapido esegue il modello congelato sui pixel effettivi e richiede
almeno94% su ciascun attributo di fit. La variante originale fallisce, quella
normalizzata passa; queste soglie diagnostiche non sostituiscono la qualificazione:

```sh
.venv/bin/python -m experiments.diagnose_semantic_learning --check baseline
.venv/bin/python -m experiments.diagnose_semantic_learning --check batchnorm
```

## Verifica completa

La correzione aggiunge BatchNorm dopo ciascuna convoluzione della CNN8×8.
Restano GELU, CrossEntropy, sei teste separate, Dropout0,2, AdamW lr0,0003,
weight decay0,01, scheduler coseno e60 epoche fisse. Il generatore non cambia.
Dopo l'ultima epoca si ricalcolano solo le statistiche BatchNorm sui pixel
di train, con Dropout disattivato. I pesi e gli RNG non cambiano. Nessuna
statistica o selezione di checkpoint usa validation.

Teacher e giudice indipendente usano5.000 immagini di train e seed314159/271828.
Il vocabolario129-token con capacità82 viene rigenerato dalle7.757 caption
corrette di train. CPU e ripresa esatta, con verifiche su sorgenti, dati e ambiente.

Le soglie di qualificazione restano quelle originali: `face_color` accuracy90%
e macro recall85%; gli altri attributi accuracy85% e macro recall75%, tutte le
classi presenti. **In questa prova devono passare tutti e sei gli attributi in
entrambi i classificatori**, prima di avviare il confronto dei generatori.
Non basta più qualificarne tre. Validation è stata osservata nei tentativi
precedenti; questa qualificazione è esplorativa, non una misura su test intatto.

Protocollo: `experiments/results/local-attribute-conditioning-normalized-protocol.json`.
Stato: `data/runs/local-attribute-conditioning-normalized/status.json`.
Log: `data/runs/local-attribute-conditioning-normalized/run.log`.

```sh
caffeinate -i .venv/bin/python -u -m experiments.local_attribute_conditioning > data/runs/local-attribute-conditioning-normalized/run.log 2>&1
```

Il confronto successivo mantiene5.000 immagini,100 epoche,31.300 aggiornamenti
per braccio, inizializzazione identica e loss MSE+CE sul solo colore contro
MSE+CE su tutti i sei attributi. Stesse richieste effettive, valutatore separato,
KID, preservazione, diversità e32 prompt brevi senza riscrittura del testo.
Un classificatore qualificato non dimostra che il generatore rispetti il prompt:
servono il confronto completo e la revisione visiva. La demo rimane invariata.
