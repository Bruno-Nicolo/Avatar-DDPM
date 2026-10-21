> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Qualificazione dei classificatori con più dettaglio spaziale

**Esito storico: qualificazione fallita dopo60/60 epoche per entrambi i classificatori.**
Solo `hair_color` passa; nessun generatore è stato allenato.
Sorgenti e checkpoint sono conservati in `data/runs/local-attribute-conditioning-spatial/frozen-spatial-attempt.zip`.
Il runner attuale esegue la [correzione con normalizzazione](local-attribute-conditioning-normalized.md);
i comandi sottostanti descrivono il tentativo storico.

Questa prova segue il fallimento del primo tentativo locale. I checkpoint,
i sorgenti e i report precedenti sono conservati in
`data/runs/local-attribute-conditioning/frozen-first-attempt.zip`;
la decisione precedente resta `qualification_failed`, senza training della diffusione.

## Diagnostica sul primo tentativo

Il confronto fra gli stessi pesi originali e una ricalibrazione train-only delle
statistiche BatchNorm non risolve la qualificazione. Dopo la ricalibrazione solo
il colore dei capelli è qualificato in entrambi i classificatori. Il giudice
originale ha accuracy di train84,1% sul colore del volto e59,2% su barba/baffi;
per la forma il teacher passa da80,0% sul train a58,6% su validation.
Quindi le statistiche BatchNorm non spiegano da sole il problema; ci sono anche
limiti di apprendimento e generalizzazione. La diagnostica non prova una singola
causa architetturale.

Report completo: `data/runs/local-attribute-conditioning/classifier-audit/metrics.json`.
Il nuovo tentativo modifica insieme rappresentazione, regolarizzazione e budget:
è una prova di qualificazione, non un'ablation dei loro singoli effetti.

## Nuova prova congelata

Le immagini restano32×32; le sei categorie semantiche non cambiano.
La CNN conserva una griglia8×8 invece di4×4, con due pooling e una convoluzione
finale64-canali. Ciascun attributo ha una testa distinta `Linear → GELU → Dropout0.2 → Linear`,
con64 unità interne. BatchNorm è rimossa: le predizioni non dipendono più dalle
sue statistiche accumulate. Il classificatore ha1.634.248 parametri; il generatore
rimane quello originale da413.443 parametri.

Teacher e giudice sono allenati da zero separatamente sulle stesse5.000 immagini
train-only, seed314159 e271828, per60 epoche fisse. Batch125 evita un ultimo batch
piccolo:40 batch per epoca. AdamW lr0,0003, weight_decay0,01, riduzione coseno
predefinita fino a0,00003. CrossEntropy pesata per frequenza delle classi,
nessuna nuova loss o funzione di attivazione. L'ultima epoca è l'unica candidata;
validation non seleziona un checkpoint migliore.

Le soglie non cambiano: colore accuracy90% e macro recall85%; gli altri attributi
accuracy85% e macro recall75%, con tutte le classi presenti in validation.
Devono passare entrambi i classificatori. Se mancano colore e almeno due attributi
aggiuntivi, la pipeline si ferma senza abbassare le soglie. Gli attributi esclusi
non vengono presentati come risolti.

Validation è già stata osservata nel tentativo precedente e ha motivato questa
nuova prova. La qualificazione è esplorativa, non una stima su un test intatto.
Il test e l'OOD restano esclusi. Teacher e giudice hanno pesi e seed diversi ma
condividono la famiglia CNN; ciò non esclude scorciatoie comuni.

## Esecuzione locale

Protocollo: `experiments/results/local-attribute-conditioning-spatial-protocol.json`.
Runner: `experiments/local_attribute_conditioning.py`.
Output: `data/runs/local-attribute-conditioning-spatial/`.
Stato: `status.json`; log: `run.log`; esiti: `eligibility.json`.

La pipeline avvia automaticamente, solo dopo qualificazione, il confronto locale
MSE + CE sul solo colore contro MSE + CE su tutti gli attributi qualificati.
Restano5.000 immagini,100 epoche e31.300 aggiornamenti per ciascun generatore,
inizializzazione identica, checkpoint locali e controlli di provenienza rigorosi.
Il confronto KID, le richieste effettive appaiate e i32 prompt brevi esatti seguono
lo stesso protocollo prospettico del tentativo locale, con revisione visiva finale.
La demo resta invariata e non viene ricreato il monitor Colab.

Avvio/ripresa compatibile:

```sh
caffeinate -i .venv/bin/python -u -m experiments.local_attribute_conditioning > data/runs/local-attribute-conditioning-spatial/run.log 2>&1
```

Backend CPU: il test di ripresa esatta su Metal resta fallito, senza aggiramenti.
La suite locale passa125 test; quello nuovo verifica la ripresa del classificatore
con Dropout, optimizer, scheduler e RNG. Mantenere il Mac acceso con coperchio aperto.
Il processo impedisce la sospensione per inattività e permette di spegnere lo schermo.
Non avviare una seconda copia mentre la prima è attiva.
