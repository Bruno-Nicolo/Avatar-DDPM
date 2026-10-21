> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Pesi della loss per capelli e colore

La prova precedente migliora diversi score automatici sui testi brevi, ma
fallisce colore e revisione visiva. Il caso originale seed42 è classificato
come ondulato dal teacher e liscio dal giudice, mentre la barba generica risponde
al testo nelle verifiche quantitative. Per questo la nuova prova mantiene
architettura, teacher/giudice, dati e politica di didascalie parziali e cambia
soltanto i pesi di due CrossEntropy.

Entrambi i bracci iniziano dagli stessi pesi del candidato a120 epoche totali.
La nuova fase dura10 epoche,3.130 aggiornamenti e50.000 presentazioni per braccio;
totale genealogico130 epoche/650.000 presentazioni. Il controllo usa0,01 per
ciascuno dei sei attributi. Il candidato usa0,03 per capelli,0,02 per colore
pelle,0,01 per gli altri. AdamW lr0,0001, CPU4 thread, batch16; optimizer,
sampler e RNG nuovi per questa fase, ripresa esatta entro la fase.

Il vocabolario è rigenerato su7.757 didascalie train e coincide con il parent:
129 token, capacità82. Teacher e giudice sono congelati e qualificati; il
generatore usa gli stessi5.000 esempi. La classe di capelli lunghi ricci ha85
immagini, senza aggiungere o alterare dati. I due pesi sono una sola impostazione
sperimentale dichiarata, non due ablation causali indipendenti.

Il protocollo fissa prima del training criteri su colore, capelli, altri attributi,
KID, preservazione, diversità e32 prompt brevi. Il replay esatto seed42 deve
superare entrambi i classificatori sui capelli lunghi ricci e sulla presenza
della barba; rimane obbligatoria anche la revisione visiva cieca, con incerti
contati come fallimenti. Nessuna scelta del checkpoint su validation, promozione
automatica o riscrittura del prompt. La demo resta quella selezionata dall'utente.

Comando: `.venv/bin/python -m experiments.reweighted_semantic_conditioning`.
La valutazione del controllo concluso procede in un processo separato mentre
si allena il candidato; il coordinatore attende esplicitamente la sua fine
prima del confronto. Entrambi leggono solo i pesi finali della rispettiva fase.
Output: `data/runs/reweighted-semantic-conditioning/`.

## Risultati finali

Entrambi i bracci hanno completato la fase: 3.130 aggiornamenti e 50.000
presentazioni, pari a 130 epoche totali nella genealogia dei pesi. Il candidato
porta il successo degli edit di colore da 87,50% a 91,41%. KID sul pannello
validation passa da 0,02873 a 0,02768; delta appaiato −0,001054,
IC95% [−0,001937; −0,000260]. Gli edit dei capelli passano da 51,56% a
53,91%, senza stabilire un miglioramento. La preservazione automatica passa
da 85,91% a 86,35%; la diversità RMSE conserva circa il 95% del controllo.

La decisione prospettica resta **fallita**. La texture sui 32 testi brevi cresce
solo di 3,125 punti negli score automatici, sotto i 10 richiesti. Nella revisione
esplorativa cieca dell'assistente le due colonne ricevono gli stessi punteggi:
barba 87,50%, lunghezza 68,75%, texture 12,50%, con incerti contati come errori.
Il prompt esatto seed42 viene classificato come capelli lunghi ondulati da
entrambi i classificatori. Il controllo visivo completo della preservazione e
la revisione umana restano pendenti. La demo non cambia.

È stato corretto un errore del valutatore: `judge_short(run)` leggeva i campioni
della prova richiesta ma salvava il report e parte degli hash nel percorso
della prova precedente. Il vecchio report è stato ripristinato byte per byte
dall'archivio, il nuovo ricalcolato nel percorso corretto. Punteggi, casi e gate
sono identici al report originariamente prodotto; nessun checkpoint è cambiato.
Il test `tests/test_semantic_report_paths.py` riproduce il difetto e passa dopo
la correzione. Il protocollo e il sorgente originali rimangono nell'archivio
`frozen-before-report-path-repair.zip`; `report-path-incident.json` registra la
riparazione successiva alla conclusione del training.
