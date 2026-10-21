> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Campionamento delle combinazioni di conditioning

La copertura deterministica dei testi corregge le combinazioni mancanti, ma
non supera la verifica generativa. La diagnosi separata su otto train con
etichette dirette nei bias del tempo fallisce l'acquisizione e non migliora il
modello testuale al budget dichiarato: quella struttura non viene adottata.
I dettagli dei ricci sono visibili nei500px originali e si attenuano a32px;
non è stato dimostrato che questa sia l'unica causa del difetto.

Il nuovo confronto modifica soltanto la distribuzione delle immagini nel
training. I5.000 file train rimangono distinti e invariati. Il controllo li
percorre in ordine mescolato senza ripetizioni per epoca. Il candidato usa
`WeightedRandomSampler` di PyTorch con ripetizione, dando uguale probabilità
a ciascuna delle290 celle osservate forma/capelli/presenza di barba. Il peso
di ogni immagine è inverso al numero di immagini della sua cella. Non si
creano combinazioni mancanti o si modificano le etichette.

A differenza della precedente CE dei capelli bilanciata, qui cambia la
frequenza effettiva delle immagini, quindi anche l'esposizione della MSE ai
pixel reali dei casi rari. Le loss e i loro coefficienti restano identici.
Il replay train-only di16 cicli/80.000 estrazioni seleziona4.995 immagini
uniche e presenta la frase originale23 volte, contro3 del controllo coperto.
Le otto frasi sono tutte presenti. Il conteggio è un replay della sequenza
reale del sampler, non una garanzia di visita di ogni immagine a ogni ciclo.

Entrambi iniziano dai medesimi pesi del candidato coperto a166 epoche, con
risultato generativo fallito conservato. Entrambi usano le didascalie coperte,
GELU, MSE e sei CE: colore0,02, capelli0,03, altri0,01; alpha minimo0,001.
Nessuna modifica all'architettura, al vocabolario o al testo di inferenza.

Budget finale fisso:5.008 aggiornamenti/80.000 presentazioni per braccio,
16 epoche complete nel controllo e16 cicli di5.000 estrazioni nel candidato.
La genealogia raggiunge910.000 presentazioni,182 passaggi equivalenti di
5000 esempi: per il candidato non sono182 epoche senza ripetizione.
AdamW lr0,0001, CPU4 thread, batch16; optimizer/sampler/RNG nuovi per questa
fase. Il checkpoint del sampler verifica anche l'hash delle probabilità e
rifiuta la ripresa con distribuzione diversa. I test confrontano la ripresa
esatta di modello, optimizer, RNG e campioni.

Vocabolario rigenerato su7.757 didascalie train:129 token/capacità82. Teacher e
giudice qualificati invariati. Criteri brevi, qualità, preservazione e diversità
restano quelli dichiarati prima dei confronti. Il fallimento primario blocca
la valutazione completa e la promozione; revisione umana ancora necessaria.
La demo resta invariata.

Protocollo: `experiments/results/resampled-semantic-conditioning-protocol.json`.
Comando: `.venv/bin/python -u -m experiments.resampled_semantic_conditioning`.
Output: `data/runs/resampled-semantic-conditioning/`.

Il primo avvio è stato fermato correttamente prima di qualsiasi aggiornamento:
l'inizializzazione rigorosa rilevava modifiche al file del dataset. Il nuovo
sampler è ora in `avatar_diffusion/training_sampling.py`, mentre il decoder
delle immagini resta byte-identico al parent. La sequenza delle estrazioni è
stata verificata identica al replay precedente. Sorgenti e protocollo del
preflight fallito sono conservati in `preflight-source-separation.zip`;
`source-layout-repair.json` registra la nuova dichiarazione prima del training.
Nessun controllo di provenienza o ripresa è stato allentato.

## Esito conclusivo

Entrambi i bracci hanno completato i5.008 aggiornamenti/80.000 presentazioni
previsti. La MSE finale di validazione passa da0,010839 nel controllo a0,011797
nel candidato. La MSE sul rumore non misura da sola la qualità delle immagini.

| Verifica automatica sui32 casi | Controllo | Candidato |
| --- | ---: | ---: |
| Presenza/assenza della barba | 100% | 100% |
| Lunghezza dei capelli | 43,75% | 62,50% |
| Tipo dei capelli | 37,50% | 40,625% |

Il guadagno sul tipo dei capelli è3,125 punti percentuali, sotto i10 richiesti.
Sul prompt originale, seed42, il teacher riconosce capelli lunghi lisci e il
giudice ricci lunghi: il criterio che richiede l'accordo di entrambi fallisce.
Entrambi riconoscono la presenza della barba con probabilità superiore a0,9.

La revisione esplorativa dei32 casi, registrata prima di aprire la nuova chiave
A/B, non conferma ricci visibili nel caso originale. Nei due bracci risultano
chiaramente corretti21/32 giudizi sulla barba,27/32 sulla lunghezza e2/32 sul
tipo dei capelli. I casi incerti sono conteggiati come fallimenti. Questi
punteggi conservativi descrivono la leggibilità visiva dei singoli attributi,
non sostituiscono quelli automatici. La familiarità con precedenti pannelli
correlati può compromettere il mascheramento dell'identità; revisione umana
ancora pendente. La barba completa è più distinguibile di quella generica.

L'esperimento fallisce i criteri primari automatici e visivi. La valutazione
completa KID/preservazione/diversità non viene eseguita, come prestabilito;
nessun miglioramento complessivo viene dichiarato e la demo resta invariata.
Il difetto nel conditioning resta aperto. Il risultato riguarda questo budget
e questa politica di campionamento, senza dimostrare che ogni possibile
bilanciamento fallirebbe. La politica cambia anche ripetizioni, ordine e
associazione tra immagini e rumore: il suo effetto non è attribuibile al solo
bilanciamento delle frequenze.

`final-decision.json` registra esito, hash dei checkpoint e verifica dei79 file
del protocollo. `short-blind-review/assistant-blind-ratings.json` conserva i
giudizi anteriori all'apertura della chiave; `scores-by-model.json` contiene
il calcolo riproducibile. Pesi, sorgenti e risultati sono conservati in
`frozen-completed-experiment.zip` con manifesto degli hash separato.
