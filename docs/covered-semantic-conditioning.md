> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Copertura delle didascalie brevi

L'audit del sampler e della RNG delle didascalie trova zero esposizioni al
prompt originale nelle fasi precedenti; sette delle otto frasi brevi risultano
assenti. Inoltre un unico booleano dei sinonimi cambia insieme barba e capelli:
la combinazione barba esplicita/ricci con sinonimo non è rappresentabile.
Non è una prova che il modello non possa comporre parole note, ma è un limite
misurato del training. La CE bilanciata dei capelli non supera il controllo
ed è ritirata; il nuovo confronto riparte dai pesi del controllo a150 epoche.

La nuova politica alterna, per ogni didascalia, una versione completa e una
breve. Le brevi alternano due gruppi complementari: forma/barba/capelli e
colore pelle/colore capelli/occhiali. Il primo gruppo visita tutte le quattro
scelte indipendenti dei sinonimi di capelli e barba. In16 epoche ogni immagine
ha8 didascalie complete e4 per ciascun gruppo: ogni attributo visibile è
supervisionato12 volte. Il colore dei capelli di una testa calva è sempre
escluso. Non si modifica un attributo o si associa un testo falso a un'immagine.

La qualificazione, senza fitting, riproduce l'intera sequenza sui5.000 train:
il prompt originale compare3 volte, una per ciascuna immagine compatibile;
le otto frasi compaiono rispettivamente3,20,2,4,34,68,4,152 volte. La scelta
di sole3 immagini compatibili limita la diversità possibile; vedere la frase
in training non prova generalizzazione a nuove combinazioni.

Controllo: politica precedente con metà didascalie complete/metà sottoinsiemi
casuali e sinonimi accoppiati. Candidato: ciclo coperto dei due gruppi e sinonimi
indipendenti. Questa è una sola politica sperimentale composta; non isola
causalmente i suoi elementi. Nessun cambiamento a immagini, vocabolario,
architettura, teacher/giudice, loss o inferenza. GELU, MSE e sei CrossEntropy,
lambda colore0,02/capelli0,03/altri0,01, alpha minimo0,001; nessun bilanciamento
per classe. Le parole di inferenza restano esattamente quelle richieste.

Entrambi hanno16 epoche/5.008 aggiornamenti/80.000 presentazioni, parent150
epoche e totale genealogico166/830.000. AdamW lr0,0001, CPU4 thread, batch16.
Optimizer/sampler/RNG nuovi per questa fase, ripresa esatta al suo interno.
Vocabolario rigenerato su7.757 testi train:129 token, capacità82.

Criteri brevi invariati: texture automatica almeno+10 punti, barba/lunghezza
entro−5 punti, entrambi i classificatori riconoscono ricci lunghi e barba nel
caso seed42; revisione con chiave nascosta, media dei tre attributi almeno+10
punti e caso originale chiaramente corretto, incerti come errori. Dopo il
superamento dei controlli primari si valutano sei attributi e KID appaiato su512
prompt. La preservazione visiva si verifica sul sottoinsieme48 casi, senza
perdita>10 punti rispetto al controllo; revisione umana ancora necessaria.
Nessuna ricerca di checkpoint intermedi o promozione automatica della demo.

Protocollo: `experiments/results/covered-semantic-conditioning-protocol.json`.
Comando: `.venv/bin/python -u -m experiments.covered_semantic_conditioning`.
Output: `data/runs/covered-semantic-conditioning/`.

## Esito finale

Entrambi i bracci completano16 epoche/80.000 presentazioni. MSE validation
0,011402 controllo,0,011393 candidato. La qualificazione di copertura passa,
ma la generazione fallisce: barba93,75% e lunghezza81,25% in entrambi, texture
37,50% controllo e34,375% candidato. Entrambi i classificatori vedono ondulati
nel caso originale seed42. Anche la revisione esplorativa non vede ricci chiari.
Decisione prospettica fallita; il driver completo, condizionato al superamento
dei controlli primari, non è eseguito. Nessuna promozione della demo.

La nuova API dei sinonimi consente combinazioni indipendenti e il ciclo
corregge la copertura misurata dei testi: questi controlli sui dati passano.
Ciò non dimostra un miglioramento della generazione o una soluzione della
composizione linguistica. Sorgenti e risultati completi sono nell'archivio
`frozen-completed-experiment.zip`; la revisione umana resta pendente.
