> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Classificatori sul train completo, generatore su5.000 esempi

La normalizzazione ha corretto il problema di apprendimento della CNN.
Con5.000 immagini, entrambi i classificatori qualificano colore del viso,
acconciatura, colore dei capelli e barba/baffi. Restano forma del viso
(81,53% in entrambi) e occhiali (accuracy85,76%/84,42%, macro74,96%/73,93%).
La qualificazione completa resta fallita e nessun generatore di quella prova
è stato avviato. Evidenza e sorgenti sono conservati nell'archivio del
[tentativo normalizzato](local-attribute-conditioning-normalized.md).

## Modifiche escluse

La diagnostica controllata usa solo esempi di train:2.048 per fit e512 esclusi
dal fit, stessi seed, CNN, optimizer e60 epoche. La forma passa dal60,35% del
riferimento al60,16% con riflessione e40,82% con traslazione massima di un pixel.
Gli occhiali passano75,59%→76,76%→58,40%. Le trasformazioni non sono adottate.
Non si deduce da questo piccolo pilot che qualsiasi augmentation sia inutile.

Report: `data/runs/semantic-generalization-diagnosis/ablation.json`.
Provenienza e prototipo scartato sono conservati nella stessa directory;
il codice delle trasformazioni è stato rimosso dal trainer attivo.

## Prova congelata

I classificatori usano tutte le7.757 immagini del solo split di train.
Il generatore mantiene la selezione di5.000 esempi,100 epoche e31.300 aggiornamenti.
Teacher e giudice hanno pesi e seed separati314159/271828; stessa CNN BatchNorm
con GELU, sei teste e Dropout0,2, stessa CrossEntropy pesata, AdamW lr0,0003
e weight decay0,01, scheduler coseno e ultima epoca60 fissa.
Batch128 lascia77 esempi nell'ultimo batch, evitando un frammento molto piccolo.
Questo aumenta anche gli aggiornamenti dei classificatori:3.660 contro2.400.
La prova qualifica un supervisore; non isola il contributo dei dati da quello
del numero di aggiornamenti. Nessuna selezione di epoca su validation.

Le statistiche BatchNorm vengono ricalcolate solo sul train, con Dropout spento.
Il vocabolario129-token/capacità82 è rigenerato dalle caption corrette di train.
Le soglie restano90% accuracy/85% macro per il colore del viso e85%/75% per
gli altri attributi, con ogni classe presente. Tutti e sei devono passare in
entrambi i classificatori. Se uno fallisce, la diffusione non parte.

## Provenienza dei due insiemi

Il protocollo distingue `classifier_train_fingerprint` e `train_fingerprint`
del generatore. Il trainer della diffusione ricostruisce l'intero split di train
e verifica nomi, contenuti di immagini/CSV e manifest del teacher.
Un teacher su un insieme differente o contenente validation/test viene rifiutato.
Il checkpoint del generatore registra la politica, il numero di immagini e
il fingerprint del teacher, separatamente dai propri5.000 esempi.
Nessun fallback accetta i vecchi teacher su5.000 immagini.

I pixel vengono decodificati una volta per dataset e riutilizzati fra i due
classificatori; i fingerprint dei file originali vengono ricontrollati fra le fasi.
La ripresa resta esatta su CPU. I126 test passano, incluso il caso con teacher
su più esempi train del generatore e il rifiuto di una provenienza con validation.

## Esecuzione e valutazione

Protocollo: `experiments/results/local-attribute-conditioning-full-teachers-protocol.json`.
Output e stato: `data/runs/local-attribute-conditioning-full-teachers/`.

```sh
caffeinate -i .venv/bin/python -u -m experiments.local_attribute_conditioning > data/runs/local-attribute-conditioning-full-teachers/run.log 2>&1
```

Dopo qualificazione completa, la pipeline confronta da zero MSE+0,01CE sul solo
colore con MSE+0,01CE per ciascuno dei sei attributi. Stesse inizializzazioni,
dati del generatore, richieste effettive e budget per entrambi i bracci.
La valutazione separata misura edit, preservazione, diversità e KID; salva anche
i32 prompt brevi esatti per la revisione visiva. Non riscrive i prompt.
Validation è già stata osservata: i risultati rimangono esplorativi.
Qualificare i classificatori non dimostra il controllo del generatore.
La demo rimane invariata e il monitor Colab non viene ricreato.

## Qualificazione completata

Entrambi i classificatori hanno completato60/60 epoche e tutti i sei attributi
superano accuracy, macro recall e presenza delle classi. Accuracy di validation:

| Attributo | Teacher | Giudice indipendente |
|---|---:|---:|
| Colore del viso | 99,48% | 99,48% |
| Forma del viso | 88,65% | 87,10% |
| Acconciatura | 96,18% | 95,77% |
| Colore dei capelli | 98,34% | 98,44% |
| Barba/baffi | 93,91% | 93,50% |
| Occhiali | 90,20% | 89,89% |

La macro recall degli occhiali è83,19%/81,30%; quella della forma88,71%/87,17%.
Il blocco dei classificatori è superato. Queste misure non sono ancora risultati
del generatore: il confronto locale di diffusione è stato avviato successivamente.
Report completi: `teacher/metrics.json`, `judge/metrics.json`, `eligibility.json`
nella directory di output.

## Esito completato

Entrambi i generatori hanno terminato100 epoche,31.300 aggiornamenti e500.000
presentazioni. Il confronto numerico fallisce la non-inferiorità del colore:
89,84%→83,59%, delta−6,25 punti, intervallo paired95%[−14,86;+1,56].
Gli altri cinque criteri numerici passano. Forma del viso0→57,81%, capelli
21,88→48,44%, barba21,09→72,66%, occhiali26,56→56,25%; colore capelli
96,88→95,31%. Sono stime del classificatore indipendente, non giudizi umani.

Il KID sul pannello512 peggiora0,02240→0,03694; delta+0,01454
[+0,01142;+0,01778], entro la tolleranza prospettica+0,02 accettata per
privilegiare il controllo. Preservazione delle predizioni84,87→86,28%; diversità
RMSE0,19997→0,18780. Non equivalgono a preservazione visiva certificata.

La revisione esplorativa cieca dei32 prompt brevi non risolve il caso originale
seed42. Successi visivi conservativi (incerto=falso), controllo→candidato:
presenza barba68,75→40,63%, lunghezza capelli28,13→15,63%, texture12,5→12,5%.
La risoluzione32px limita i giudizi. Sono state esaminate anche le prime quattro
modifiche di colore/forma/capelli/barba; la revisione visiva completa della
preservazione resta pendente. Nessuna promozione automatica.

Evidenza originale e sorgenti sono congelati in
`data/runs/local-attribute-conditioning-full-teachers/frozen-completed-experiment.zip`.
La nuova prova sulle descrizioni parziali è separata:
`experiments/results/partial-semantic-conditioning-protocol.json`.
Questo risultato storico rimane fallito anche se la nuova prova migliora.
