> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Richieste generiche: curriculum breve e supervisione coerente

La demo è già stata sostituita con il checkpoint semantico scelto esplicitamente
dall'utente e pubblicata nel commit66e63dc. Questo esperimento successivo non
cambia automaticamente la demo e non annulla gli esiti precedenti.

Il problema è riproducibile con il testo esatto
`a cartoon avatar with a broad face, with facial hair, long straight hair.`,
seed7: la demo selezionata viene classificata con capelli corti invece di
lunghi. `experiments.check_coarse_prompt` salva immagine, previsioni e hash e
restituisce un errore con `--check` quando il target richiesto non è rispettato.
È un controllo del sintomo generativo, distinto dai test del codice.

Il candidato modifica la metà breve delle didascalie di training: sottoinsiemi
di1,2,3,5 o6 attributi visibili, ordine variabile, lunghezza generica
`long hair`/`short hair` e presenza generica di barba/occhiali. La metà completa
resta nel formato canonico. I quattro attributi parziali sono esclusi per
verificare un formato compositivo non insegnato direttamente. Le didascalie
calve o di lunghezza ambigua mantengono le descrizioni e le etichette originali;
il colore dei capelli invisibile non viene richiesto nelle didascalie brevi.

Una richiesta generica non impone uno stile fine. I logits delle categorie
compatibili vengono aggregati con logsumexp e confrontati con Cross Entropy
sulla categoria generale. Fine e coarse non possono supervisionare insieme
la stessa riga/attributo. Gli attributi omessi non ricevono loss. La MSE sui
pixel rimane attiva per ogni immagine. Non sono aggiunti parametri, attivazioni,
nuovi tipi di loss o riscritture all'inferenza: U-Net/Transformer originali,
GELU, MSE e CE, teacher e giudice congelati.

Il confronto cambia curriculum testuale e granularità coerente delle etichette
insieme; non isola l'effetto causale del solo ordine o delle sole parole.
Il controllo usa il curriculum coperto precedente, con gli stessi pesi iniziali,
immagini estratte, rumore, optimizer nuovo, learning rate e numero di update.

Entrambi iniziano dall'esatto checkpoint della demo scelta, SHA256
`ec771286dba1708b2078a56b2002cff19569e0c7809e8e30754d8386a10de56b`.
Budget fisso:12 cicli di5.000 estrazioni con ripetizione,3.756 aggiornamenti e
60.000 presentazioni per braccio, CPU4 thread, batch16, AdamW lr0,0001.
Seed nuovo condiviso20261018, senza ripetere la sequenza seed42 del parent.
La genealogia arriva a970.000 presentazioni/194 passaggi equivalenti; il
campionamento con ripetizione non equivale a194 epoche complete.
Coefficienti CE invariati: colore0,02, capelli0,03, altri0,01; alpha minimo0,001.

Il vocabolario viene rigenerato sulle7.757 sole didascalie train e verificato
identico a quello del parent:129 token, capacità82. Il replay train-only del
nuovo curriculum contiene2.463 vincoli generici long,4.857 short,8.494 presenza
di barba e8.369 presenza di occhiali. I target negativi restano rappresentati;
nessun token sconosciuto è accettato. Tutti i155 test passano prima del training,
inclusa la ripresa esatta di modello, optimizer, sampler e RNG del nuovo percorso.

Per preservare la provenienza anche durante modifiche contemporanee al codice,
il training usa un runtime congelato. I sorgenti forward/data sono quelli
originali archiviati con il parent; solo trainer, curriculum e loss vengono
aggiornati. Gli hash dei sorgenti forward devono ancora coincidere esattamente
con il checkpoint: i controlli di inizializzazione e resume non sono allentati.

La nuova conferma comprende24 richieste inglesi di quattro attributi, quattro
seed0,1,7,42:16 frasi/64 prove per ciascun attributo. Lunghezza long/short e
presenza/assenza sono bilanciate. I testi sono dichiarati prima del training e
vengono passati invariati all'inferenza; le32 frasi già esaminate non sono la
nuova conferma. Anche la demo scelta viene valutata sugli stessi nuovi testi.

Obiettivo assoluto: almeno70% per ciascun attributo e per le richieste long
separatamente, oltre alla revisione visiva esplorativa. Criterio relativo,
distinto dall'obiettivo assoluto: un braccio merita confronto di qualità se
migliora long di almeno10 punti sulla demo scelta, non perde oltre5 punti
nella media degli altri cinque attributi o singolarmente su barba/occhiali e
non peggiora la correttezza congiunta dei quattro attributi. Un mancato70%
assoluto non impedisce quindi di valutare un miglioramento pratico relativo.

Per un braccio promettente il KID viene confrontato su512 testi/seed abbinati
con il pannello già misurato della demo scelta, con tolleranza sul limite
superiore bootstrap95 della differenza ≤+0,02. La qualità è distinta dal
conditioning. La revisione visiva ha colonne mascherate e un seed preselezionato
per frase; giudizi salvati prima della chiave, dubbi conteggiati come fallimenti.
La revisione umana resta pendente.

Il giudice ha recall reale elevata sui long e short, ma riconosce solo3/7 calvi:
la calvizie automatica non è una soglia primaria di questa conferma. Questo
non corregge il classificatore né dimostra che il problema calvo sia risolto.
Le frasi sono progettate manualmente nel vocabolario del progetto; non stimano
la qualità su inglese arbitrario. Il teacher e il giudice condividono famiglia
architetturale, con pesi/seed diversi; i loro risultati richiedono verifica visiva.

Protocollo: `experiments/results/generic-caption-conditioning-protocol.json`.
Comandi: `python -m experiments.generic_caption_conditioning prepare` per una
nuova dichiarazione, poi `run` per il runtime già congelato. Un protocollo
esistente non viene sovrascritto. Output: `data/runs/generic-caption-conditioning/`.

## Risultati dei prompt di conferma

Training completato per entrambi i bracci: 3.756 update, 60.000 presentazioni,
413.443 parametri. MSE di validazione iniziale identica, 0,009116; finale
0,008328 nel controllo e 0,008621 nel candidato. La MSE non misura da sola
il rispetto del prompt.

| Attributo richiesto | Demo selezionata | Controllo | Candidato generico |
| --- | ---: | ---: | ---: |
| Colore pelle | 50,00% | 46,88% | 78,13% |
| Forma viso | 65,63% | 59,38% | 68,75% |
| Lunghezza capelli | 64,06% | 67,19% | 90,63% |
| Colore capelli | 87,50% | 79,69% | 90,63% |
| Presenza barba | 85,94% | 79,69% | 82,81% |
| Presenza occhiali | 57,81% | 60,94% | 70,31% |
| Solo richieste capelli lunghi | 34,38% | 46,88% | 84,38% |
| Tutti i quattro attributi insieme | 18,75% | 17,71% | 44,79% |

Sono percentuali del giudice sul nuovo pannello di 24 frasi, quattro seed;
64 prove/attributo, 32 long e 96 congiunte. Il candidato supera il criterio
relativo dichiarato; il controllo no. Nessun modello raggiunge il criterio
automatico assoluto: il candidato resta a 68,75% sulla forma del viso.
L'effetto sui long è presente anche rispetto al controllo con uguale budget:
+37,50 punti, intervallo bootstrap per frase [21,88; 53,13]. Rispetto alla demo
selezionata: +50,00 punti [31,25; 65,63]. Questi intervalli descrittivi sono
calcolati dopo il training e non cambiano le soglie dichiarate.

La revisione visiva esplorativa salva tutti i 288 giudizi prima della chiave:
nel candidato pelle 16/16, forma 12/16, lunghezza 16/16, colore capelli 15/16,
barba 6/16 e occhiali 8/16 chiaramente corretti. I dieci casi barba incerti
sono fallimenti, senza contarli come successi del classificatore. Il criterio
visivo assoluto quindi fallisce. Il campione è piccolo e la revisione umana
resta pendente. Il vantaggio visivo sui capelli non dimostra barba/occhiali
risolti; questi sono i problemi successivi da affrontare.

La riproduzione iniziale seed 7 ora passa il controllo automatico long in
entrambi i bracci; il singolo esempio non isola l'effetto del curriculum.
Sul testo originale dell'utente, invariato, seed 42, il candidato viene
classificato long e con barba ma ovale invece di round. Il dettaglio curly
non è un criterio primario e la barba richiede ancora controllo visivo. La demo
selezionata era già giudicata corretta sui tre vincoli per questo seed: il
confronto diagnostico non dimostra un guadagno sul singolo prompt originale.

Il candidato è salvato separatamente. La demo resta sulla scelta esplicita
dell'utente; non confondere questa regola operativa con una bocciatura del
miglioramento relativo misurato. I risultati di qualità e conservazione
completano il confronto prima di considerare un'altra sostituzione.

La media presenza/assenza non basta a descrivere il controllo: gli occhiali
richiesti sono corretti in 18/32 casi (56,25%), rispetto a 9/32 nella demo;
la loro assenza in 27/32 (84,38%). La barba richiesta è giudicata presente in
32/32, ma la sua assenza solo in 21/32 (65,63%, contro 27/32 nella demo).
Il punteggio automatico non sostituisce la visibilità a 32×32 pixel.

## Conservazione delle richieste complete

Lo stesso pannello storico di 32 contesti × quattro seed, con sei modifiche
per contesto, misura 128 richieste/attributo. È una verifica descrittiva di
conservazione, non una nuova conferma indipendente.

| Attributo modificato | Demo selezionata | Candidato generico |
| --- | ---: | ---: |
| Colore pelle | 89,06% | 91,41% |
| Forma viso | 83,59% | 71,88% |
| Lunghezza capelli | 79,69% | 81,25% |
| Colore capelli | 99,22% | 97,66% |
| Presenza barba | 96,88% | 92,19% |
| Presenza occhiali | 88,28% | 88,28% |

La conservazione delle previsioni sugli attributi non modificati passa da
90,28% a 89,46%. Questo non garantisce la conservazione visiva. Il candidato
non domina la demo: migliora i prompt brevi, ma perde 11,72 punti sulla forma
nelle richieste complete e 4,69 sulla barba. La scelta dipende da questi
compromessi, senza annullare i fallimenti dell'obiettivo assoluto.

## Qualità e sorgenti finali

Il KID completo su 512 testi/seed abbinati migliora da 0,025630 a 0,021639.
La differenza è −0,003991, intervallo bootstrap abbinato al 95%
[−0,005700; −0,002343]; inferiore è meglio. Supera la tolleranza dichiarata
e mostra un miglioramento su questo pannello di validazione. Non misura
l'incertezza tra addestramenti indipendenti e non dimostra preferenza visiva
su ogni immagine. Sedici posizioni fisse, con i testi effettivamente usati,
conservano esempi di guadagni sui capelli e cambiamenti della silhouette.

Il criterio relativo è positivo; quelli automatico e visivo assoluti falliscono.
Il 68,75% automatico sulla forma è vicino alla preferenza dell'utente di circa
70%, quindi non va usato da solo per negare i guadagni. Barba/occhiali visibili
e conservazione della forma nelle didascalie complete restano i limiti principali.
Il candidato rimane un'opzione migliore per il nuovo pannello di richieste
brevi, con questi compromessi; non una soluzione generale del conditioning.

`checkpoints/generic-caption-conditioning-pilot/` contiene entrambi i pesi,
risultati, pannelli, caratteristiche KID di riferimento e sorgenti congelati.
Il driver originale aveva un problema latente di serializzazione dei booleani
NumPy quando tutti gli attributi passavano: un adattatore dichiarato prima dei
risultati converte solo gli scalari JSON, senza modificare metriche o modelli.
Il sorgente originale viene archiviato prima di correggere il cast nel driver
corrente. Il protocollo storico e i suoi hash non vengono riscritti.
Preflight: 155 test; verifica finale dello snapshot proposto: 156 test, inclusa
la regressione del report e la ripresa esatta del nuovo curriculum. Le modifiche
contemporanee locali ai sorgenti forward sono lasciate intatte e fuori dal commit.

## Successiva scelta esplicita della demo

Dopo il confronto completato, l'utente ha richiesto di usare il candidato nella
demo. Il checkpoint corrente è quindi
`checkpoints/generic-caption-conditioning-pilot/candidate/checkpoint.pt`, SHA256
`25d3321a6f539d8d0407fed78cf1e9e8ae22746e227bb0ea19105a016a17bb9b`.
La scelta accetta le regressioni sulle didascalie complete in cambio del
miglioramento sui prompt brevi e del KID. Le indicazioni precedenti sulla demo
invariata descrivono lo stato alla fine dell'esperimento; non sono la scelta
corrente. Esiti, hash, criteri e revisione umana pendente restano invariati.
