# Verifica della forma negli edit di colore

## Cosa abbiamo verificato

Il modello a 16.000 step migliora KID e accuratezza dei prompt originali, ma il
probe segnala una minore conservazione della forma durante gli edit di colore.
Questo controllo separa una revisione visiva esplorativa dalla sensibilità del
probe alla luminosità. Non modifica pesi, training, soglie o scelta della demo.

La revisione usa tutti i 16 prompt di validation già fissati e i seed 0 e 1:
32 coppie originale/edit per ciascun modello stratificato, 8k e 16k. I due membri
hanno lo stesso seed e differiscono nel prompt soltanto per il colore della faccia.
Sono incluse 16 coppie identiche e 16 coppie con sola trasformazione gamma 0,7.
Non sono usati test/OOD. Non sono stati scelti esempi in base al loro aspetto.

Il protocollo e le schede sono stati salvati prima della lettura delle immagini.
L'assistente ha letto soltanto le otto schede con ID anonimi, ordine casuale e
ordine A/B casuale. Tutti i 96 giudizi sono stati salvati prima di aprire la chiave
che associa i casi ai modelli. Le etichette dei modelli erano nascoste; l'aspetto
delle immagini e la conoscenza dei risultati precedenti possono comunque
suggerirne l'identità. Non è una valutazione umana né un giudice visivo calibrato.

## Revisione visiva esplorativa

La domanda era: il contorno visibile della faccia cambia? Colore, capelli, occhi
e accessori non determinano il giudizio. `same` significa nessun cambiamento
chiaro del contorno visibile, non una certificazione di geometria invariata.
Quando il contorno è sfocato o coperto, il giudizio è `uncertain`.

| Coppie | Nessun cambiamento chiaro | Cambiamento visibile | Incerte |
|---|---:|---:|---:|
| Stratificato 512, 8k | 26 | 0 | 6 |
| Stratificato 512, 16k | 21 | 2 | 9 |
| Controllo identico | 15 | 0 | 1 |
| Controllo gamma | 15 | 0 | 1 |

I due casi giudicati diversi sono 088 e 096, entrambi del modello a 16k. Le note
sono in `assistant-ratings.json`; non sono state corrette dopo la lettura della
chiave. Un controllo identico e uno gamma restano incerti perché il contorno
non è leggibile: non sono conteggiati come cambiamenti. I casi incerti restano
nel denominatore e non diventano automaticamente successi o fallimenti.

Questo piccolo controllo non stabilisce non inferiorità o superiorità. Non
esclude cambiamenti reali e non conferma l'entità della regressione del probe.
Non confronta direttamente il modello a 16k con il checkpoint della demo.

## Controllo automatico sulla luminosità

Su tutte le 128 immagini originali di ciascun modello, senza spostare coordinate,
una trasformazione RGB gamma cambia il giudizio di forma del probe:

| Modello | Gamma 0,7 | Gamma 1,3 |
|---|---:|---:|
| 512/8k | 45,31% | 34,38% |
| 512/16k | 39,84% | 28,13% |

Gamma 1 riproduce sempre il giudizio originale. Tutte le 1.024 predizioni di forma
salvate nelle valutazioni originali sono state riprodotte esattamente. Il problema
non è un disallineamento tra righe e immagini. Le trasformazioni gamma non spostano
pixel, ma cambiano contrasto e visibilità dei bordi. Il test mostra sensibilità
fotometrica; non misura direttamente l'errore del probe sugli edit generati e non
è una simulazione del cambiamento di colore richiesto dal prompt.

## Decisione e prossimo passo

Non attribuiamo tutto il problema al generatore e non assolviamo il generatore
in base alla sola revisione dell'assistente. I gate congelati restano falliti;
la demo mantiene il checkpoint 128/8k. Non viene avviato altro training.

Il prossimo passo utile è raccogliere giudizi umani sulle stesse schede, senza
mostrare chiave e risultati, e confrontarli con il probe. `ratings-template.json`
è pronto per una valutazione separata. Non aggiungere layer o una loss basata su
questo probe prima di avere una misura affidabile del contorno. Il precedente
esperimento di probe con augmentation gamma resta respinto: questa verifica
non giustifica ripeterlo o promuoverlo. Una nuova metrica richiede un protocollo
separato prima dei risultati e non riscrive la decisione storica.

## Riproduzione

Dalla radice del repository, con i tensori delle valutazioni originali:

```sh
.venv/bin/python -m experiments.review_shape_edits \
  --control data/runs/stratified-512-conditioning \
  --candidate data/runs/stratified-512-16000-conditioning \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --output data/runs/shape-edit-review-reproduced

.venv/bin/python -m experiments.summarize_shape_review \
  --directory experiments/results/shape-edit-review \
  --ratings experiments/results/shape-edit-review/assistant-ratings.json \
  --output data/runs/shape-edit-review-rechecked.json
```

I tensori di input sono negli output di valutazione ignorati da Git; le schede,
i giudizi, le chiavi e gli hash sono conservati qui. I comandi per rigenerare le
valutazioni sono nei README dei checkpoint. `SHA256SUMS` copre questo bundle.
