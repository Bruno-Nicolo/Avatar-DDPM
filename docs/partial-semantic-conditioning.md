> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Descrizioni parziali per il conditioning

Il modello con sei loss migliora diverse modifiche su didascalie complete ma
fallisce la non-inferiorità del colore e il caso breve dell'utente. Il nuovo
confronto verifica una politica di training con descrizioni parziali, senza
riscrivere il testo in inferenza e senza modificare l'architettura.

Entrambi i bracci iniziano dagli stessi pesi del candidato precedente a100 epoche,
con SHA256 esplicito. Si caricano esclusivamente i pesi, dopo controlli su rete,
vocabolario, sorgenti forward, dati e identità train/validation. Optimizer,
sampler e RNG ripartono per la nuova fase. La ripresa entro la fase mantiene i
controlli esatti su configurazione, sorgenti, ambiente, dati e RNG.

La fase predefinita dura20 epoche,6.260 aggiornamenti e100.000 presentazioni per
braccio. Totale genealogico:120 epoche e600.000 presentazioni. AdamW lr0,0001,
batch16, CPU4 thread; nessun limite Colab. Teacher e giudice indipendente sono
quelli qualificati sui7.757 esempi train; il generatore usa gli stessi5.000.
Il vocabolario è rigenerato sulle sole didascalie train e confrontato esattamente
con quello del parent:129 token, capacità82.

Il controllo usa didascalie complete. Il candidato conserva metà complete;
nell'altra metà seleziona uniformemente1–6 attributi semantici visibili,
mantenendo l'ordine relativo canonico. Metà di queste descrizioni brevi usa alias
fedeli: `long tight curls` può diventare `long curly hair`; una barba o baffi
positivi possono diventare `with facial hair`. Non si assegnano alias positivi
alle immagini senza barba/baffi. Il colore dei capelli invisibile su una testa
calva è escluso dalle descrizioni parziali.

La loss rimane MSE+0,01 CE per attributo, ponderata per alpha. Gli attributi
omessi non ricevono CE. La frase generica sulla barba usa CE binaria
assenza/presenza aggregando i logit degli stili positivi; non impone uno stile
che il testo non specifica. La selezione dei testi usa un RNG locale al passo,
indipendente dal rumore di diffusione. I pixel rimangono identici.

Il protocollo definisce prima del training i confronti su modifiche complete,
KID, preservazione, diversità e32 richieste brevi esatte. La valutazione visiva
cieca è obbligatoria; i classificatori da soli non certificano ricci o barba.
È una riparazione mirata dopo l'analisi dei prompt falliti, non una verifica
su linguaggio mai ispezionato. Non cambia la demo né il precedente esito fallito.

Comando: `.venv/bin/python -m experiments.partial_semantic_conditioning`.
Stato e log: `data/runs/partial-semantic-conditioning/`.

## Esito della fase20

Entrambi i bracci hanno completato6.260 aggiornamenti e100.000 presentazioni,
quindi120 epoche genealogiche includendo il parent. Il candidato fallisce la
non-inferiorità del colore:97,66→92,97%, delta−4,69 punti con paired95
[−10,16;0]. Capelli52,34→42,97%, forma72,66→72,66%, barba81,25→78,91%,
occhiali70,31→64,06%, colore capelli100→100%. KID0,02328→0,03161,
delta+0,00833[+0,00660;+0,01029], entro la tolleranza predefinita+0,02.
La preservazione delle predizioni89,11→87,16% peggiora, entro il margine10pp;
la diversità RMSE0,16300→0,17549 cresce. Non sono giudizi umani.

Il giudice automatico sui32 casi brevi misura barba62,5→100%, lunghezza18,75→78,13%,
texture9,38→43,75%. La revisione esplorativa cieca con nuova randomizzazione,
registrata prima della chiave, è molto più prudente: barba56,25→53,13%,
lunghezza65,63→68,75%, texture0→12,5%. Incerto=falso. Il guadagno medio
visivo è4,17 punti, inferiore ai10 richiesti, e il caso originale seed42
rimane non chiaramente corretto. La revisione umana resta pendente. Dei pannelli
completi sono stati esaminati i primi quattro edit sui capelli; nessun esito
positivo di preservazione visiva completa è dichiarato.

Un controllo train-only su32 immagini bilanciate mostra che cambiare solo testo
cambia la probabilità della barba di88–99 punti: l'ipotesi che il modello ignori
semplicemente quel testo è smentita. Teacher e giudice riconoscono soprattutto
barbe a sottogola nei casi generici, meno evidenti visivamente di una barba piena.
Non si introduce una nuova architettura o una loss controfattuale su quella
ipotesi smentita. Il replay esatto seed42 fallisce invece in entrambi i
classificatori sui capelli: teacher="long wavy hair", judge="long straight hair".

Esito complessivo: fallito. Evidenza e sorgenti originali:
`data/runs/partial-semantic-conditioning/frozen-completed-experiment.zip`.
La nuova prova separata modifica solo i pesi delle CE su capelli e colore;
non modifica questo esito storico né la demo.
