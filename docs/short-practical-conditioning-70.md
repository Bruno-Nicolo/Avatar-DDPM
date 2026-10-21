> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Controllo pratico su richieste brevi

Questa valutazione separata verifica il candidato che ha superato70% sulle
richieste complete e lo confronta con la demo attuale. Non esegue training,
non modifica la demo e conserva gli esiti dei precedenti esperimenti.

Il protocollo `experiments/results/short-practical-conditioning-70-protocol.json`
è stato congelato prima di generare le immagini del confronto. Contiene32
frasi brevi inglesi, tre attributi ciascuna, e i seed0,1,7,42. Ogni attributo
ha16 frasi/64 prove automatiche. Barba e occhiali hanno otto richieste di
presenza e otto di assenza. I capelli hanno sei richieste di lunghezza lunga,
sei corta e quattro di assenza. I colori mantengono le categorie originali;
forme, colori e target sono riportati integralmente nel protocollo.

Sedici frasi usano le triplette forma/capelli/barba o colore viso/colore
capelli/occhiali, già coperte dalle ultime didascalie di training. Le altre
sedici mescolano forma/colore viso/occhiali o capelli/colore capelli/barba.
Alcune clausole sono ordinate diversamente. Il confronto non isola l'effetto
dell'ordine: non è una coppia controllata di ogni singola frase.

Le richieste includono sia formulazioni generiche, come `long hair`,
`with facial hair` e `with glasses`, sia esemplari più specifici, come
`long straight hair`, `a full beard` e `thin framed glasses`. Nessuna richiede
una particolare texture riccia. Si valuta solo la lunghezza dei capelli;
le classi di lunghezza ambigua restano `other`. Le probabilità dei diversi
stili di barba/occhiali vengono sommate per decidere presenza/assenza.
Gli attributi non richiesti non vengono conteggiati come errori o successi.

La soglia automatica è almeno70% di corrispondenza per ciascuno dei sei
attributi, misurata dal giudice congelato indipendente dal training del
generatore. Il teacher è una diagnosi ausiliaria di accordo, non un criterio
aggiuntivo. Si riportano intervalli bootstrap per frase e la frequenza di
successo congiunto sui tre attributi richiesti; non si richiede che il limite
inferiore dell'intervallo superi70%.

La revisione esplorativa usa un seed per ognuna delle32 frasi, selezionato
prima dei risultati e bilanciato sull'intero pannello. Sono16 casi visivi per
attributo. Il criterio richiede almeno12/16 chiaramente corretti in ciascun
attributo; i casi incerti sono fallimenti. Le colonne sono mascherate con una
nuova assegnazione casuale e i giudizi vanno salvati prima di aprire la chiave.
La familiarità con precedenti immagini può compromettere il mascheramento;
la revisione umana resta pendente.

Ogni frase usa token già presenti nei vocabolari dei due checkpoint. Questo
non valuta inglese arbitrario o parole nuove. Le frasi sono progettate dopo
le diagnosi precedenti: non sono un campione indipendente casuale di tutte le
richieste possibili. Il testo dichiarato viene passato invariato al modello,
senza canonicalizzazione o ampliamento. Il prompt originale dell'utente con
`long curly hair` resta invariato nei controlli precedenti; queste nuove
frasi sono richieste di valutazione distinte e non lo sostituiscono.

I due checkpoint hanno architettura, dati e budget diversi. Il confronto
serve a misurare l'utilità pratica, non a isolare l'effetto causale della
loss. Il precedente KID0,01074→0,02563 vale per il suo pannello di richieste
complete: non è una nuova misura di qualità sui prompt brevi.

Due test specifici verificano copertura e bilanciamento dei target, assenza
di richieste contraddittorie sul colore dei capelli calvi e calcolo delle
metriche esclusivamente sugli attributi richiesti.

Comando: `.venv/bin/python -u -m experiments.evaluate_short_practical_conditioning`.
Output: `data/runs/short-practical-conditioning-70/`.

## Risultati

Il confronto ha completato128 immagini per modello,256 in totale. Ogni
attributo richiesto ha64 prove automatiche.

| Attributo | Demo | Candidato |
| --- | ---: | ---: |
| Colore del viso | 37,50% | 67,19% |
| Forma del viso | 23,44% | 67,19% |
| Lunghezza dei capelli | 35,94% | 46,88% |
| Colore dei capelli | 51,56% | 65,63% |
| Presenza della barba | 65,63% | 96,88% |
| Presenza degli occhiali | 70,31% | 79,69% |

Il candidato migliora le sei stime puntuali, ma supera70% solo su barba e
occhiali: il criterio automatico richiede la soglia per ogni attributo e
fallisce. La correttezza congiunta dei tre attributi richiesti passa da
13/128=10,16% a40/128=31,25%. Una media globale per attributo non sostituisce
la capacità di rispettare tutta la richiesta.

Il giudizio visivo esplorativo del candidato raggiunge14/16 su colore e forma
del viso e12/16 su lunghezza, colore dei capelli, barba e occhiali. Il criterio
visivo sul singolo seed preselezionato passa, mentre quello automatico sui
quattro seed fallisce. Questi esiti restano distinti. La demo ottiene9/16
colore viso,2/16 forma,7/16 lunghezza,15/16 colore capelli,7/16 barba,8/16
occhiali. I giudizi sono stati registrati prima di aprire la nuova chiave;
il mascheramento può comunque essere compromesso dalla familiarità visiva.
La conferma umana resta pendente.

La discrepanza sulla lunghezza ha richiesto un controllo di affidabilità del
giudice, senza cambiare il metodo dopo aver visto i risultati. Sui dati reali
il giudice riconosce correttamente solo3/7 casi calvi: il risultato automatico
0/16 sui calvi generati non prova che nessuna immagine sia visivamente calva.
La sua recall reale è invece189/191 per capelli lunghi e347/361 per corti.
Escludendo soltanto per diagnosi i target calvi, il candidato raggiunge
30/48=62,50%:23/24 sui corti e7/24 sui lunghi. Questo controllo successivo non
sostituisce i criteri congelati e non modifica il fallimento dichiarato.
La debolezza maggiore misurabile resta quindi la lunghezza lunga; non riguarda
soltanto il tipo di ricci. I campioni reali calvi sono pochi e non consentono
una stima precisa della generalizzazione del classificatore per quella classe.

Nelle triplette forma/capelli/barba già coperte dal curriculum il candidato
raggiunge31,25% sulla lunghezza, contro62,50% nel gruppo misto
capelli/colore/barba. Le frasi differiscono anche per target e ordine: non si
può attribuire questa differenza alla sola familiarità delle triplette.
Tutti i token sono noti; non sono stati osservati errori di caricamento o
troncamento dei testi. Questo non dimostra la causa unica del difetto.

## Esito e passo successivo

L'esperimento fallisce il criterio pratico completo sui prompt brevi. Il
candidato rimane migliore della demo su queste misure, ma non risolve il
conditioning libero al70% per ogni attributo. Il risultato positivo sulle
richieste complete e il relativo compromesso KID rimangono validi nel loro
ambito; non vengono estesi ai prompt brevi. Nessun nuovo training o cambio
di checkpoint della demo è stato eseguito.

Un successivo confronto mirato dovrebbe rendere le didascalie di training e
la supervisione coerenti con richieste generiche di lunghezza, presenza e
combinazioni di attributi. La sola copertura delle due triplette non ha
risolto questo test. Prima di allenare un nuovo candidato occorre dichiarare
un confronto separato e nuovi prompt di conferma, evitando di scegliere i
pesi sui32 casi ormai ispezionati. È una proposta di esperimento, non una
correzione già dimostrata; nessuna nuova architettura è adottata qui.

`final-decision.json` conserva l'esito e i confronti abbinati. I giudizi visivi
sono in `visual-review/assistant-blind-ratings.json`; il controllo della
classe calva e la misura sui soli capelli visibili sono in
`metric-reliability-audit.json`. Sorgenti, pesi, immagini e risultati sono
archiviati in `frozen-completed-evaluation.zip`, con manifesto SHA256 e
verifica di tutti i contenuti.

## Integrità dei sorgenti

Dopo il completamento e la verifica dei risultati, il file del workspace
`avatar_diffusion/text_encoder.py` è stato modificato. Il controllo successivo
ha rilevato l'hash diverso; quella modifica non viene sovrascritta né associata
al training o alla valutazione già terminati. La versione esatta dichiarata
nel protocollo è stata recuperata dall'archivio verificato del confronto
precedente. Tutti i35 input dichiarati sono conservati in `frozen-inputs/` e
riverificati contro gli hash originali. L'audit finale legge questi input e i
report già salvati senza importare i sorgenti modificati. L'incidente e i
tempi dei file sono registrati in `post-evaluation-source-change.json`.
I controlli di provenienza non sono stati allentati e i risultati non sono
stati ricalcolati con la nuova versione del workspace.
