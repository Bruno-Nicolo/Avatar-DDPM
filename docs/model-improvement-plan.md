> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Piano di miglioramento del modello

Data: 9 ottobre 2026. Questo documento definisce gli esperimenti e i criteri di
accettazione; non presenta le modifiche proposte come già implementate o validate.

## Punto di partenza verificabile

La demo e il codice di questo checkout usano
`checkpoints/conditional-full-32x32-step5000/checkpoint.pt`: DDPM a 32×32,
413.635 parametri, U-Net con 32 canali base, Transformer a due strati di larghezza
64 e una cross-attention a 8×8. Il training comprende 7.757 immagini, circa
20,6 passaggi sul train e 100 timestep con schedule lineare scalata.

La [valutazione salvata](conditioning-evaluation.md) trova, sui 32 prompt ordinari:

| Misura | Risultato |
| --- | ---: |
| Colore richiesto riconosciuto, due seed | 10,94% |
| Forma richiesta riconosciuta, due seed | 25,00% |
| Cambio di colore predetto dopo una modifica testuale | 3,13% |
| Cambio di forma predetta dopo una modifica testuale | 0% |
| RMSE della modifica del colore / del cambio di seed | 0,00949 / 0,12940 |

I test verificano maschere, gradienti verso il testo, sensibilità numerica al
prompt e ripresa esatta del training. Non verificano che gli attributi generati
corrispondano al testo. L'overfit riuscito su quattro coppie dimostra
memorizzazione, non generalizzazione. Le immagini di valutazione mostrano
dettagli poco definiti e cambiamenti minimi fra le modifiche del prompt.

In `data/runs/` rimangono artefatti di esperimenti a 64×64 e di CFG; alcune
directory corrispondenti sotto `checkpoints/` contengono solo cache Python.
Non sono il modello caricato dalla demo e il codice corrente non implementa
quelle configurazioni. Prima di riutilizzarle servono sorgenti, pesi, manifest e
protocollo coerenti: il nome di una directory non prova che un modello sia disponibile.

## 1. Rendere misurabile la fedeltà al prompt

Prima di modificare il training, estendere `evaluate_conditioning.py` per usare
un pannello fisso di prompt di validation e almeno otto seed per prompt. Tenere
test ordinario e OOD per la valutazione finale, dopo la scelta del modello.
Congelare ID, prompt e seed prima degli esperimenti e salvarli con gli hash.

Misurare separatamente colore e forma del volto, capelli e occhiali. Per ciascun
attributo confrontare due prompt che differiscono solo in quel campo usando
lo stesso intero flusso di rumore. Registrare:

- accuratezza del valore richiesto e accuratezza congiunta degli attributi;
- successo della modifica: cambia verso il valore richiesto, non soltanto verso
  un valore diverso;
- conservazione degli attributi non modificati;
- matrici di confusione, accuratezza per classe e diversità fra seed;
- intervalli di confidenza con bootstrap per prompt, mantenendo insieme i suoi seed.

Confrontare con caption rimescolate e con un predittore che usa solo le frequenze
del train. Un miglioramento del RMSE da solo non basta: può indicare un cambiamento
visivo semanticamente sbagliato. Estendere il giudice solo dopo aver verificato
ogni nuova testa su immagini reali di validation. La forma OOD richiede una
valutazione umana cieca: il giudice attuale riconosce solo il 38,16% e il 28,48%
delle forme reali nelle due combinazioni escluse.

## 2. Allineare descrizioni e immagini

Controllare visivamente un campione stratificato del train, confrontando ogni
frase con il relativo CSV e l'immagine. Le caption attuali descrivono 18 campi,
anche il colore delle montature quando non ci sono occhiali: quei valori non
sono osservabili e non devono diventare obiettivi di fedeltà visiva.

Primo esperimento sui dati: descrivere solo gli attributi visibili e ridurre le
clausole relative a dettagli non distinguibili a 32×32. Derivare nuovamente
vocabolario esclusivamente dal train; calcolare la capacità combinando i valori
più lunghi di tutti i 18 attributi, con separatori e BOS/EOS (82 token nel formato
completo attuale). Il massimo osservato nel train, 79, non copre tutte le
combinazioni supportate. Conservare gli stessi
ID dei quattro split. Qualunque modifica delle caption richiede un nuovo run e
una rappresentazione salvata coerente; non adattare silenziosamente vecchi pesi.

Per supportare prompt brevi, addestrare anche su sottoinsiemi di clausole del
train. Valutare separatamente caption complete e parziali; gli attributi omessi
restano liberi. Nella demo rendere esplicite le parole fuori vocabolario, oggi
convertite in `<unk>`. Il modello corrente non è addestrato per prompt italiani
o linguaggio libero: un'interfaccia italiana può comporre le frasi inglesi
supportate, senza fingere una comprensione linguistica non misurata.

## 3. Rafforzare il condizionamento

La singola cross-attention a 8×8 è un possibile collo di bottiglia, da verificare
con un confronto controllato. Aggiungere per primo un secondo punto di
cross-attention nel decoder a 16×16, mantenendo invariati canali, schedule,
caption e budget. Il confronto deve isolare questo intervento.

Successivamente provare classifier-free guidance (CFG): omettere l'intero testo
nel 10% degli esempi di training e apprendere un contesto nullo valido. Non
usare una maschera completamente vuota, che l'encoder attuale rifiuta.
Durante il sampling usare
`eps = eps_null + s * (eps_text - eps_null)`, con `s = 1, 2, 3` valutati sulla
validation. `s=1` equivale alla predizione condizionata. Il ramo nullo deve
essere addestrato; non basta aggiungere un moltiplicatore al checkpoint attuale.
La CFG scambia qualità e diversità: scegliere il valore che migliora la fedeltà
senza produrre campioni ripetuti o colori saturi.

Riferimento: [Ho e Salimans, Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598).
I valori proposti sono punti di partenza sperimentali, non risultati sul dataset.

## 4. Migliorare contorni e dettagli

Solo dopo un miglioramento semantico misurato, confrontare in sequenza:

1. Media mobile esponenziale dei pesi (EMA), iniziando da decay 0,999. Salvare
   anche lo stato EMA per una ripresa riproducibile; confrontare pesi grezzi e
   mediati sugli stessi prompt.
2. Schedule coseno a parità di 100 timestep, con nuovo training. Non cambiare
   la schedule soltanto in inferenza: altererebbe il processo appreso.
3. U-Net con 64 canali base a 32×32, poi risoluzione nativa 64×64. Separare
   l'effetto della capacità da quello della risoluzione e misurare il costo.

EMA e schedule coseno hanno precedenti nel
[lavoro di Nichol e Dhariwal](https://arxiv.org/abs/2102.09672) e nella
[implementazione degli autori](https://github.com/openai/improved-diffusion).
Il loro beneficio su questi avatar resta da verificare.

Usare KID con estrattore e hash dei pesi documentati, stessa trasformazione RGB
e stesso numero di immagini per ogni confronto. Un estrattore preaddestrato
eventualmente usato per la sola metrica resta esterno al generatore e al suo
condizionamento; dichiararlo nel report. Riportare numerosità, subset KID,
dispersione fra subset e intervalli fra campioni. Non interpretare piccoli
scarti su poche immagini come miglioramenti certi.
Affiancare una revisione cieca di contorni, simmetria, sfondo e accessori,
includendo tutti i seed prestabiliti. Non usare sharpening come prova di
miglioramento del modello. Registrare tempo per immagine, memoria e parametri.

## Sequenza operativa e criteri di accettazione

| Fase | Azione | Condizione per procedere |
| --- | --- | --- |
| A | Congelare baseline, pannello validation e revisione delle caption | Risultati riproducibili e giudici verificati per attributo |
| B | Pilot su 128–256 esempi train stratificati, quattro-pair overfit come controllo | Fedeltà migliore di caption rimescolate su validation; nessun collasso fra seed |
| C | Seconda cross-attention, poi CFG in run distinti | Miglioramento semantico e conservazione degli attributi non modificati |
| D | EMA, coseno, larghezza, risoluzione in successione | Miglioramento visivo/KID senza regressione del controllo testuale |
| E | Valutazione finale ordinaria e composizionale | Risultati per attributo, per seed e per combinazione, con limiti del giudice dichiarati |

Come obiettivi iniziali di prodotto, da fissare prima dei run: almeno 80% di
accuratezza sul colore ordinario, 70% di successo delle modifiche del colore e
80% di conservazione degli altri attributi misurabili. Sono soglie proposte,
non prestazioni raggiunte; forma, capelli e occhiali richiedono obiettivi
separati compatibili con l'affidabilità del rispettivo giudice. Non dichiarare
il condizionamento riuscito perché supera soltanto la baseline debole.

Confrontare inizialmente a pari esempi visti, registrando anche tempo trascorso;
ripetere soltanto il candidato migliore con tre seed di training. Stabilire
un tetto di compute per fase, poi scegliere i checkpoint sulla validation
usando fedeltà e qualità insieme, non soltanto la MSE sul rumore. Se il pilot
fallisce, interrompere lo scaling e correggere dati o percorso del testo.

Tutti i run principali mantengono generatore, encoder e denoiser addestrati da
zero, come richiesto dall'assegnazione. Il piano non richiede nuovi modelli
preaddestrati nel percorso di generazione.

## Verifica del checkout

Il 9 ottobre 2026: `.venv/bin/python -m unittest discover -s tests -v`:
20 test superati. Il successivo pannello di validation si esegue con:

```sh
.venv/bin/python -m avatar_diffusion.evaluate_conditioning \
  --checkpoint checkpoints/conditional-full-32x32-step5000/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --split validation --seeds 0 1 2 3 4 5 6 7 --ordinary 16 \
  --output data/runs/improvement-validation-baseline
```

L'audit iniziale usava 16 prompt e 64 generazioni, con un protocollo precedente
al pannello di validation; non è il pannello su cui ottimizzare gli esperimenti.

L'esecuzione è terminata in 21,30 secondi di sampling. Sugli otto prompt
ordinari, il colore richiesto è riconosciuto nel 6,25% delle 16 generazioni
originali; le otto modifiche della forma non cambiano mai la forma predetta.
Il RMSE medio delle modifiche di colore è 0,01065, quello del cambio di seed
0,13125. Il campione ridotto conferma il debole controllo osservato nella
valutazione precedente; non sostituisce la sua stima su più prompt.
Risultati completi, tensori e griglia sono salvati nella directory dell'audit
`data/runs/conditioning-audit-20261009`, ignorata da Git. In quell'audit non è
stato eseguito un nuovo training.

La successiva implementazione del pannello di validation e i suoi risultati
sono descritti in [conditioning evaluation](conditioning-evaluation.md#validation-protocol-for-improvement-experiments-2026-10-09).

## Stato dopo i pilot

I [confronti controllati](../experiments/README.md) su caption visibili,
proiezione del testo nei blocchi residui e obiettivo velocity non hanno superato
i criteri di promozione. Nessuno modifica la demo. Il controllo e tutti i pilot
usavano già 82 posizioni; la correzione del calcolo del limite rende coerenti i
nuovi run senza invalidare quei confronti. Il checkpoint storico della demo
resta a 79 posizioni e richiede nuovo training per coprire ogni combinazione.

Il prossimo confronto isola l'accesso spaziale al testo: applica la stessa
cross-attention a 16×16 nelle feature dell'encoder e nel relativo skip verso il
decoder, oltre al bottleneck a 8×8. La larghezza coincide, quindi non occorre
aggiungere pesi. Questa scelta precede un'eventuale nuova attention nel decoder
proposta nella fase C e ne verifica il beneficio con un costo di implementazione
minore. Budget, caption, obiettivo noise e soglie restano quelli congelati.
Il completamento del training non costituisce una promozione: occorrono il
confronto semantico e la verifica visiva. Scaling e valutazione finale restano
subordinati a un risultato positivo.

Il confronto con attention condivisa è terminato senza superare il gate.
Successivamente il solo controllo originale è stato proseguito da 3.000 a
8.000 aggiornamenti sugli stessi 128 esempi. KID su 512 prompt di validation
scende da 0,4534 a 0,0692; la demo storica ottiene 0,1678 sullo stesso pannello.
L'accuratezza del colore sale dal 4,69% al 22,66% e le modifiche corrette dallo
0,78% al 12,50%. Conservazione, accuratezza della forma e diversità non superano
il gate: il [checkpoint candidato](../checkpoints/conditional-pilot-128-32x32-step8000/README.md)
è salvato separatamente e la demo non viene sostituita.

L'audit fotometrico del giudice trova il 19–24% di predizioni della forma
modificate da variazioni gamma su immagini reali con geometria invariata.
La priorità successiva è validare un giudice della forma più robusto e una
revisione cieca della geometria prima di ulteriori aggiunte al generatore.
Questo limite non trasforma retroattivamente un pilot fallito in uno riuscito.
I [risultati completi](../experiments/README.md#duration-result-and-saved-candidate)
separano il miglioramento misurato della qualità dai problemi ancora aperti del
condizionamento. Nessun nuovo layer è stato aggiunto al candidato salvato.

## Esito degli step successivi: giudice e caption parziali

Il confronto controllato del giudice con augmentation gamma conserva
l'accuratezza sulle immagini originali e migliora la stabilità fotometrica,
ma non raggiunge il miglioramento minimo dell'accuratezza a gamma 0,7.
Il giudice originale rimane quindi quello usato per entrambi i generatori.
Non è stata eseguita una revisione umana cieca, né dichiarata una calibrazione
del nuovo giudice sulle immagini generate.

Il training con caption parziali è stato confrontato a 8.000 aggiornamenti,
stesse 128 immagini e stesso modello del candidato precedente. La MSE di
validation scende a 0,01790, ma il successo delle modifiche di colore con
caption complete scende dal 12,50% all'1,56%. Sui prompt brevi il piccolo aumento
del successo sul colore non è conclusivo, mentre il successo delle modifiche
della forma peggiora. Entrambi i pannelli falliscono il gate semantico.
Non viene eseguito uno scaling né sostituito il candidato precedente.
Il training con caption parziali resta confinato allo script sperimentale;
nessun peso o layer aggiuntivo entra nel generatore della demo.

I [risultati e i confronti appaiati](../experiments/README.md#partial-caption-result-rejected)
distinguono il miglioramento della loss dal peggioramento del controllo testuale.
La valutazione KID non è stata eseguita dopo questo fallimento e non si
attribuisce al candidato una migliore qualità visiva. Il prossimo intervento
deve ancora dimostrare un vantaggio semantico prima di essere promosso.

## Modello usato dalla demo

Su richiesta dell'utente, la demo usa ora il checkpoint con la migliore qualità
misurata disponibile: `conditional-pilot-128-32x32-step8000`, con caption complete
e capacità di 82 token. La scelta per la demo non modifica gli esiti dei gate:
il controllo indipendente degli attributi rimane inaffidabile. I futuri confronti
devono aggiornare la demo quando identificano un modello migliore, mantenendo
espliciti i risultati di qualità e condizionamento.

## Esito CFG

Il confronto CFG mantiene architettura, dati e 8.000 aggiornamenti, usando
contesto BOS/EOS nel 9,92% effettivo degli esempi. Guidance 2, fissata come
confronto principale, migliora KID da 0,0692 a 0,0628 sul pannello di 512 prompt.
L'intervallo appaiato della differenza full-panel è [−0,00990, −0,00148].
Le modifiche corrette del colore scendono però dal 12,50% al 7,81%, e la
conservazione del colore dopo una modifica della forma dall'85,16% al 76,56%.
Anche guidance 1 e 3 falliscono il gate semantico; non viene selezionata una
scala diagnostica e non occorre il pannello di conferma disgiunto già congelato.

Il [checkpoint CFG](../checkpoints/conditional-cfg-pilot-128-32x32-step8000/README.md)
è conservato per riprodurre il miglioramento della qualità e il peggioramento
dell'editing. La demo mantiene il modello precedente come compromesso verificato
tra qualità e controllo degli attributi. Non si promuove una configurazione
soltanto perché ottiene KID più basso; restano validi i criteri semantici
concordati prima del confronto. Nessun layer o peso aggiuntivo è stato introdotto.

## Audit prima del prossimo training

L'[audit logico](model-logic-audit.md) non trova un blocco nel percorso di training,
nel testo o nel sampler dei checkpoint attuali. Corregge due controlli mancanti
nel comparatore, senza cambiare gli esiti salvati del candidato a 512 immagini e
CFG. La suite contiene ora 79 test. Il prossimo confronto proposto riguarda
soltanto più aggiornamenti sullo stesso sottoinsieme a 512 immagini, con qualità
come obiettivo principale e conservazione delle capacità semantiche come vincolo.
I criteri vanno congelati prima del run; la demo rimane sul checkpoint verificato.

## Esito della continuazione a 16.000 aggiornamenti

La continuazione esatta sul sottoinsieme stratificato di 512 immagini è completa,
senza modifiche ad architettura, selezione, ottimizzatore o prompt. KID scende da
0,10465 a 0,03294; la demo misura 0,06922. L'accuratezza del colore nei prompt
originali sale dal 27,34% al 42,19%. Il checkpoint finale, i confronti appaiati e
il protocollo preventivo sono nel [bundle a 16k](../checkpoints/conditional-stratified-512-32x32-step16000/README.md).

Il gate di durata fallisce: la conservazione della forma durante gli edit di
colore scende dal 69,53% al 53,13%, la non inferiorità degli edit di colore non
è stabilita e la diversità RMSE resta al 79,0% del controllo, sotto l'80% richiesto.
Rispetto alla demo fallisce soltanto il gate di conservazione degli attributi
non modificati. Il probe della forma è sensibile al colore: questo risultato
non dimostra da solo una modifica della geometria reale. La demo resta invariata.
Il prossimo intervento dovrebbe verificare la conservazione della forma con
una valutazione indipendente su edit appaiati, prima di aggiungere capacità al
modello o prolungare ancora il training. Le soglie di questo esperimento restano
immutate; una nuova valutazione richiede un protocollo dichiarato prima dei risultati.

## Controllo indipendente degli edit

La [revisione con etichette nascoste](../experiments/results/shape-edit-review/README.md)
è completa come analisi esplorativa dell'assistente. Su 32 coppie per modello,
512/8k ha 0 cambiamenti visibili e 6 casi incerti; 512/16k ha 2 cambiamenti visibili
e 9 incerti. Questo non costituisce una verifica umana o un superamento dei gate.
Il probe cambia classe anche applicando soltanto gamma al 28–40% delle immagini
originali a 16k. Le predizioni originali sono riprodotte esattamente, quindi non
è emerso un errore di allineamento delle valutazioni. Prima di modificare il
training, servono giudizi umani sui contorni nelle schede già preparate. Pesi,
architettura e demo restano invariati.

## Esito dell'esperimento sull'ordine degli attributi

Su richiesta dell'utente, il controllo visivo è affidato all'assistente; non è
richiesta una revisione degli esempi da parte dell'utente. La revisione resta
esplorativa e non viene presentata come validazione umana.

Il test senza training conferma una forte sensibilità all'ordine delle 18 frasi,
con contenuti e seed invariati. Due continuazioni identiche a budget di 2.000
aggiornamenti confrontano ordine fisso e 50% ordine fisso / 50% mescolato. Il
mescolamento riduce la sensibilità del 39%, ma peggiora gli edit di colore
(35,16% → 18,75%), l'accuratezza del colore originale (42,19% → 21,88%) e KID
(0,02446 → 0,03510). La modifica è respinta, senza cambiare architettura o demo.
La loss sul rumore leggermente migliore non compensa questi peggioramenti.

Il controllo a ordine fisso raggiunge KID 0,02446, migliore dello 0,03294 a 16k,
ma non supera tutti i margini del confronto con la demo. I gate storici restano
immutati. [Pesi, protocollo e controlli visivi](../checkpoints/caption-order-512-32x32-step18000/README.md)
sono conservati. Questo esito non giustifica aggiungere layer o prolungare ancora
il mescolamento automaticamente: la robustezza all'ordine, da sola, non equivale
a un miglioramento del condizionamento semantico.

## Acquisizione su otto immagini bilanciate

Il test è completo e non modifica il testo in generazione. Due reti identiche
partono da zero e ricevono 8.000 aggiornamenti su quattro colori × due forme.
La rete a ordine fisso ricostruisce correttamente tutti i 64 prompt originali,
ma solo il 3,13% dei prompt invertiti e l'1,56% di quelli mescolati. Contraddire
il colore aumenta l'errore sul rumore dell'11,26%, sotto il 25% richiesto.
La risposta alla forma supera questo controllo, ma alcuni edit cambiano anche
capelli e identità: non è un controllo indipendente riuscito.

La rete con ordine variato ricostruisce l'85,94% / 78,13% / 70,31% dei casi
nei tre ordini, ma contraddire colore o forma cambia l'errore soltanto dello
0,08–2,49%. Falliscono tutti i controlli di uso dei singoli attributi. Ho
controllato tutte le sei schede di edit: molti cambiamenti richiesti vengono
ignorati. Nessuna rete supera il protocollo; la demo resta invariata.

Il risultato dimostra che la rete può ricostruire le otto identità nell'ordine
appreso, senza dimostrare che controlli separatamente gli attributi. Gli altri
attributi distinguono le immagini: usarli come scorciatoia è un'ipotesi plausibile,
non una causa provata. Il passo mirato successivo è preparare esempi appaiati in
cui cambia un solo attributo, verificandone disponibilità e provenienza, e usare
sempre descrizioni complete e fedeli. Prima di aggiungere capacità alla rete,
questo permetterebbe di dare un segnale di apprendimento più diretto. Il test
attuale non esclude un diverso regime di ottimizzazione e non misura la
generalizzazione del modello su 512 immagini.

[Protocollo, pesi, metriche e controllo visivo](../checkpoints/attribute-learning-8-32x32-step8000/README.md)
sono conservati. I 102 test passano; configurazioni, pesi iniziali e stati casuali
sono stati verificati, compreso il caricamento standard con prompt di 82 token.

## Disponibilità delle coppie con un solo attributo diverso

Il controllo di tutti i 7.757 esempi di training trova zero coppie esatte per
colore e zero per forma, anche ignorando il colore degli occhiali quando sono
assenti. Per gli otto soggetti del test, le alternative più vicine differiscono
in almeno cinque altri attributi. Non costituiscono bersagli controfattuali.
Il [report riproducibile](../experiments/results/attribute-pair-availability.json)
conserva gli hash di manifest, metadati e codice. Nessun CSV di test/OOD è letto.

Il renderer originale non è presente nel progetto e non è distribuito nelle
pagine ufficiali consultate: il repository ufficiale contiene il sito web.
L'ipotesi precedente di training su coppie esatte richiede quindi dati ulteriori.
Queste coppie sono utili per isolare gli attributi, ma non sono indispensabili
per apprendere da un dataset più vario. Nessuna modifica ai prompt è introdotta.

L'utente ha escluso AdaGN. L'intervento architetturale approvato da valutare è una
cross-attention con pesi dedicati nel decoder a 16×16, mantenendo quella a 8×8.
È distinto dal pilot respinto con pesi condivisi nell'encoder. Il confronto deve
isolare questa aggiunta, senza cambiare anche dati, descrizioni, canali o profondità,
e richiede un miglioramento degli edit senza regressioni di qualità/conservazione.

## Esito della cross-attention dedicata nel decoder

Il pilot approvato è completo: aggiunge 6.336 parametri (+1,53%) dopo la risalita
a 16×16, mantenendo la cross-attention a 8×8. Non usa AdaGN e non cambia i prompt.
Riparte dal checkpoint a 16k e viene confrontato con il controllo a 18k già
conservato, sulle stesse 512 immagini e con 2.000 aggiornamenti aggiuntivi.
Pesi e stati AdamW preesistenti, primo errore della continuazione, RNG e ordine
dei dati sono verificati; il contributo nuovo parte da zero e riceve gradienti.

Gli edit di colore passano dal 35,16% al 36,72%, ma l'intervallo del guadagno
comprende zero e non è raggiunta la soglia di cinque punti. Gli edit di forma
passano dal 7,81% al 7,03%. Non è dimostrata la non inferiorità richiesta della
conservazione della forma durante gli edit di colore. Il limite noto del probe
resta valido: questo controllo non dimostra da solo una variazione geometrica.

KID 0,02446 → 0,02435 e sensibilità all'ordine 0,12154 → 0,12125 sono sostanzialmente
invariati: entrambi gli intervalli del cambiamento comprendono zero. Ho rivisto
tutte le otto schede dei 32 casi fissi a seed0/1: le immagini e le risposte agli
edit sono molto simili, e restano cambiamenti di capelli/colore quando si
riordinano le frasi. I 112 test passano, ma il pilot non supera i criteri semantici.

[Pesi, protocollo, risultati e revisione](../checkpoints/decoder-attention-512-32x32-step18000/README.md)
sono conservati. L'aggiunta non entra nella rete di produzione né nella demo.
È una continuazione a budget finito: non dimostra che la stessa architettura
addestrata da zero non possa migliorare. Prima di accumulare altri layer, resta
utile verificare una maggiore varietà di esempi con la rete attuale.

## Training su 1.024 immagini, rete invariata

Il training da zero è completo: 8.000 aggiornamenti, batch 16, 128.000 esempi e
125 epoche. Usa descrizioni complete a ordine fisso e il tokenizer da 82 token.
La loss di validazione sul rumore termina a 0,01679. Il mescolamento delle frasi
non è attivo: questo esperimento misura l'espansione del dataset a pari budget.

Rispetto al pilot 512/8k, il successo degli edit resta uguale: 29,69% per il
colore e 0,78% per la forma. Migliora la conservazione del colore durante gli edit
di forma, 81,25%→95,31%. KID è 0,10665 contro 0,10465: l'intervallo appaiato della
differenza sul pannello completo comprende zero, quindi non dimostra un
miglioramento o peggioramento della qualità rispetto a 512/8k.

Rispetto alla demo falliscono la confidenza del guadagno di colore, la non
inferiorità degli edit di forma, quella dell'accuratezza del colore originale e
la qualità. KID della demo è 0,06922; la differenza appaiata completa è
+0,037446 [0,030202;0,045680]. Passano conservazione degli attributi non modificati,
diversità e numero di parametri. Ho controllato tutte le 32 coppie visive:
alcuni cambi di colore funzionano, ma molti cambi di forma sono quasi ignorati.

La demo resta invariata. [Pesi, protocollo, metriche e revisione](../checkpoints/conditional-stratified-1024-32x32-step8000/README.md)
sono salvati; i 112 test passano e gli stati casuali finali coincidono con il
pilot precedente. Questo risultato riguarda 125 esposizioni per immagine,
contro 250 nel pilot 512/8k: non esclude che un diverso budget aiuti, ma non
dimostra che aumentare soltanto il dataset risolva il condizionamento.


### Completed 512-image training at equal mean exposure

The [32k checkpoint](../checkpoints/conditional-stratified-512-32x32-step32000/README.md)
reaches 1,000 mean exposures per image, matching demo 128/8k. Additional training
from 16k improves KID 0.03294 → **0.01642**, color-edit success 35.16% → **68.75%**,
and original-color accuracy 42.19% → **64.84%**, with paired evidence for all three.
Shape-edit success remains 6.25%. Seed RMSE falls 0.09765 → 0.05386. The frozen
preservation and diversity gates fail, so the demo stays unchanged. This is a
quality/color improvement with unresolved shape control and a diversity tradeoff,
not evidence that more training generally worsens the model. All 32 fixed visual
cases were inspected by the assistant; all 112 tests pass. Full reports, protocol,
raw samples, control features and exact-resume checks are in the checkpoint bundle.


### Current demo selection: explicit user priority

The user subsequently requested replacing the demo with `conditional-stratified-512-32x32-step32000`.
Measured image quality and color control take priority; reduced seed diversity is
secondary. The original failed experimental decisions above remain unchanged.
The demo now uses the final 512-image / 32k checkpoint explicitly, with exact
requested prompt text. Attribute control and preservation are the next priority.
Selection and checkpoint hash are recorded in `experiments/results/demo-selection.json`.


### Reported short-prompt compliance limitation

The [seed-42 diagnosis](../experiments/results/demo-prompt-regression/README.md)
reproduces the user request on previous/current checkpoints, verifies exact CLI
output and checks four seeds with matched hair/beard requests. There is no loading
or token-limit bug. Hair/beard and short-caption compliance were missing from
the promotion evidence. Add these explicit semantic/preservation cases before
choosing the next training intervention; current metrics alone do not justify
adding attention. No new training or prompt rewriting is introduced.


### Corrected hair/facial-hair supervision before further training

The short-caption continuation was aborted after the [original-image audit](../experiments/results/hair-label-audit/README.md).
The complete-caption control reached 34k; the candidate has no final checkpoint
or acceptance result. Inconsistent project-written labels were revised for
66 hairstyle IDs and six facial-hair IDs, including short curls described as
long and a mustache described as a goatee. This is a plausible learning obstacle,
not proof of the entire old/new demo difference.

Next training must use corrected labels and the regenerated training vocabulary,
then evaluate actual hair/beard/short-request compliance and quality/color on
matched prompt text. Do not add layers before testing corrected supervision.
The current 32k demo and exact seed 42 output remain unchanged. Existing model
weights have not learned these corrections. Quality comparisons now require
actual `prompts`, so changed captions cannot masquerade as a matched panel.


### Corrected-label 32k result

The [final corrected-caption checkpoint](../checkpoints/conditional-corrected-labels-512-32x32-step32000/README.md)
completes 32k updates/1,000 exposures. Matched actual-text KID is 0.01473 versus
0.01643 for the reevaluated current demo; paired interval does not establish a
quality improvement. Color edits are 74.22% versus 69.53%; confidence non-inferiority
is not established. Short beard/hair compliance remains weak and the exact user
request fails. All32 short and32 full-edit cases were inspected. The current demo
stays unchanged; correcting labels alone is not evidence of robust short-text
understanding. The corrected-label checkpoint remains available as a clean
starting point for a separately declared short-caption experiment.


### User-selected corrected-caption demo

The user subsequently requested the demo use `conditional-corrected-labels-512-32x32-step32000`.
The checkpoint is now selected explicitly; original failed acceptance reports
remain unchanged. Four complete 18-attribute test prompts and commands are saved
in `docs/demo-prompts.md`, with exact token/metadata records in
`experiments/results/demo-long-prompts.json`. Short-prompt limitations remain.


The user subsequently explicitly selected corrected1024/32k for the demo after reviewing these results. The checkpoint is now used explicitly; the original failed experimental acceptance decision and all short-prompt/preservation limitations remain unchanged.
