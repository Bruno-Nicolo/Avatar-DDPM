> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Valutazione pratica del conditioning con soglia del70%

Questa è una nuova valutazione di checkpoint esistenti, autorizzata dopo che
l'utente ha accettato circa70% di precisione per attributo e ha escluso la
necessità di distinguere finemente i ricci. Non modifica gli esiti o i criteri
dei precedenti esperimenti e non esegue nuovo training.

Si confrontano la demo esplicitamente selezionata
`checkpoints/conditional-corrected-labels-1024-32x32-step32000/checkpoint.pt`
e il candidato finale del campionamento bilanciato
`data/runs/resampled-semantic-conditioning/candidate/checkpoint.pt`.
Il primo è il riferimento storico SiLU; il secondo è GELU. Dati, budget e
architettura differiscono: il confronto serve alla scelta pratica, non isola
l'effetto causale della loss.

Il protocollo è congelato prima della generazione in
`experiments/results/practical-conditioning-70-protocol.json`. Usa32 contesti
presi deterministicamente dalla validazione, con capelli visibili per rendere
misurabile il colore, e quattro seed0,1,7,42. Ogni contesto produce un'immagine
originale e sei modifiche di un solo attributo per ciascun seed/modello.
Il testo effettivo è conservato nel protocollo; nessuna riscrittura avviene
all'inferenza. Le combinazioni forma/colore riservate allo split OOD sono escluse.

Le misure riguardano colore e forma del viso, colore e lunghezza dei capelli,
presenza della barba e degli occhiali. Per la lunghezza si sommano le
probabilità delle categorie fine corrispondenti a corti/lunghi/assenti.
Bob, capelli medi e acconciature di lunghezza ambigua restano nella categoria
`other`, senza essere forzati nelle tre classi richieste. Barba e occhiali
sommano tutte le probabilità delle rispettive categorie presenti. I testi
usano esemplari specifici: buzz cut/capelli lunghi lisci/calvizie,
barba completa/assenza, montatura sottile/assenza. Questo non dimostra la
correttezza di ogni stile né delle richieste brevi generiche.

La soglia pratica è almeno70% di corrispondenza al target per ciascun attributo,
non una media tra attributi. Si riportano separatamente il successo di modifica
(corrispondenza al target e previsione diversa dall'immagine originale), la
preservazione delle altre previsioni, i risultati per target e gli intervalli
bootstrap per contesto. Non si richiede che il limite inferiore dell'intervallo
raggiunga70%; una stima puntuale superiore alla soglia non è una garanzia.

Una revisione esplorativa su16 coppie contesto/seed per attributo è selezionata
prima dei risultati: contesti di indice pari, seed alternati. Sono mostrate
immagine originale e modificata per entrambi i modelli con colonne mascherate.
Il target visivo richiede almeno70% di casi chiaramente corretti per attributo
(almeno12/16); i dubbi contano come fallimenti. La familiarità con precedenti
immagini può compromettere il mascheramento; la verifica umana resta pendente.

Il giudice congelato, mai aggiornato qui, ottiene sulle969 immagini reali di
validazione: colore viso99,48%, forma87,10%, lunghezza capelli97,32%, colore
capelli98,44% su962 casi visibili, presenza barba98,04%, presenza occhiali97,83%.
La macro recall delle quattro classi di lunghezza, inclusa `other`, è84,12%.
Queste misure non certificano l'accuratezza sulle immagini generate.

La validazione è già stata usata nei precedenti esperimenti: i risultati sono
esplorativi e non costituiscono un test finale indipendente. Il confronto non
produce una nuova misura KID e non promuove automaticamente il candidato.
Prima di sostituire la demo, un candidato utile richiederebbe un confronto
abbinato di qualità e una verifica dei compromessi effettivi.

Comando: `.venv/bin/python -u -m experiments.evaluate_practical_conditioning`.
Output: `data/runs/practical-conditioning-70/`.

## Risultati semantici

Entrambi i modelli hanno completato896 generazioni:32 contesti ×4 seed ×
(originale +6 modifiche). I128 casi per attributo sono abbinati per testo e seed.

| Attributo richiesto | Demo: corrispondenza | Candidato: corrispondenza | Candidato: modifica riuscita |
| --- | ---: | ---: | ---: |
| Colore del viso | 89,84% | 89,06% | 85,16% |
| Forma del viso | 26,56% | 83,59% | 76,56% |
| Lunghezza dei capelli | 56,25% | 79,69% | 73,44% |
| Colore dei capelli | 98,44% | 99,22% | 99,22% |
| Presenza della barba | 94,53% | 96,88% | 92,19% |
| Presenza degli occhiali | 79,69% | 88,28% | 82,03% |

Il candidato supera70% sia nella corrispondenza alla richiesta sia nella
misura più stretta di modifica riuscita, per tutti i sei attributi. La demo
non raggiunge la soglia sulla forma e sulla lunghezza. L'intervallo bootstrap
per contesto della corrispondenza capelli del candidato è68,73–90,63%:
l'incertezza non permette di garantire che la precisione reale sia superiore
al70%, anche se la stima puntuale lo è.

La preservazione media delle altre previsioni è86,33% nella demo e90,28% nel
candidato. È accordo tra previsioni prima/dopo: non prova da sola che ogni
attributo non richiesto sia visivamente corretto o conservato.

I giudizi visivi sono stati salvati prima di leggere la chiave A/B. Il
candidato raggiunge16/16 su colore viso e capelli,14/16 su forma, lunghezza e
barba,13/16 sugli occhiali; supera quindi il criterio esplorativo su tutti gli
attributi. La demo ottiene rispettivamente15/16,16/16,6/16,14/16,14/16,11/16
(ordine: colore viso, colore capelli, forma, lunghezza, barba, occhiali).
La revisione è dell'assistente e usa riferimenti train-only; la conferma umana
resta pendente. Su96 coppie sono ancora visibili casi ambigui e cambiamenti
non richiesti, in particolare nella forma dei capelli durante modifiche del
colore. Il piccolo sottoinsieme visivo può divergere dalla misura automatica
su128 casi, come avviene per la lunghezza dei capelli della demo.

## Confronto di qualità separato

Dopo il superamento dei criteri pratici del candidato, è stato congelato un
ulteriore protocollo, prima di generare le immagini del confronto di qualità:
`data/runs/practical-conditioning-70/quality-protocol.json`. Usa512 descrizioni
reali di validazione con gli stessi testi effettivi e gli stessi seed nei due
modelli, i pesi ufficiali Inception già disponibili localmente e il confronto
KID abbinato. Riutilizza come tolleranza moderata il limite superiore
bootstrap95 della differenza candidato−demo ≤+0,02, impiegato nei confronti
precedenti. Questa valutazione non riapre né sostituisce il fallimento
prospettico del precedente esperimento sui ricci.

## Limite sulle richieste brevi

Un controllo retrospettivo separato riproduce il testo originale esatto:
`a cartoon avatar with a round face, with facial hair, long curly hair.`
Non richiede la texture riccia e non altera i criteri principali. Alcuni
risultati del candidato erano già noti dal precedente esperimento: questo
controllo non è una conferma prospettica indipendente.

Sui quattro seed0,1,7,42 il giudice misura viso rotondo0/4→4/4, lunghezza
lunga0/4→2/4 e presenza barba2/4→4/4 (demo→candidato). La revisione visiva
non mascherata non conferma però una barba chiaramente visibile in tutti i
casi del candidato: alcuni menti appaiono puliti o ambigui. Quindi il100%
automatico sulla presenza della barba non certifica il controllo visivo della
richiesta generica. `exact-short-comparison.png` conserva il confronto e
`exact-short-visual-notes.json` queste limitazioni. Quattro seed di una frase
non sono una stima generale di accuratezza sui prompt brevi.

Il risultato principale sopra70% riguarda le descrizioni complete e gli
esemplari dichiarati; non risolve ogni combinazione libera o frase generica.

## Esito conclusivo e compromesso

Il KID sull'intero pannello abbinato512, calcolato in float64, è0,0107448
nella demo e0,0256303 nel candidato: più basso è migliore. La differenza è
+0,0148855, intervallo bootstrap abbinato95% [+0,0127450,+0,0173687]. La
qualità misurata peggiora, ma il limite superiore rimane sotto la tolleranza
+0,02 dichiarata prima di questo confronto. Non è un miglioramento della
qualità, né la differenza KID si traduce in una percentuale di qualità visiva.
La media KID sui sottoinsiemi casuali, distinta dal KID sull'intero pannello,
replica per la demo il valore storico0,01126.

Il candidato supera i criteri di questa nuova valutazione pratica: almeno70%
su ciascuno dei sei target automatici e visivi esplorativi e qualità entro la
tolleranza prevista. Forma del viso e lunghezza migliorano rispettivamente di
57,03 e23,44 punti percentuali; gli intervalli abbinati per contesto sono
[45,31,68,75] e[13,28,33,59] punti. Anche gli occhiali migliorano nella misura
automatica, con un intervallo abbinato della differenza [0,78,17,19] punti.
Questi intervalli descrivono l'incertezza sul pannello di validazione, non
quella tra training indipendenti. La scelta del candidato privilegia il
controllo dei target misurati rispetto alla qualità della demo.

Il risultato non annulla il fallimento del precedente esperimento prospettico
sui ricci. Non dimostra70% su ogni frase o acconciatura: il controllo breve e
il caso con ricci lunghi del pannello qualità mostrano limiti anche nella
lunghezza. Non è quindi una soluzione completa del conditioning libero.
La revisione umana resta pendente; la demo rimane sul checkpoint già scelto
dall'utente, senza promozione automatica del nuovo candidato.

Tutte le valutazioni sono terminate. `final-decision.json` raccoglie le misure,
gli intervalli, i criteri e il controllo breve separato. I tre test specifici
verificano la somma delle probabilità di presenza, la gestione delle lunghezze
ambigue e le modifiche reali degli attributi su casi di validazione leciti.
I sorgenti congelati, pesi, immagini, feature KID e report sono conservati in
`frozen-completed-evaluation.zip`, con verifica di ogni contenuto e manifesto
SHA256 separato.
