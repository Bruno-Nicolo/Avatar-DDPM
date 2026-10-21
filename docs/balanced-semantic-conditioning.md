> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# CrossEntropy dei capelli bilanciata per classe

Il peso minimo della CE al rumore alto migliora la texture automatica dal50%
al59,375% e MSE validation0,011718→0,011379, ma fallisce il caso originale sui
ricci. Questa prova riparte per entrambi i bracci dal medesimo candidato a140
epoche, conservando il suo risultato fallito. KID e qualità visiva di quel
ramo non sono stati stabiliti.

L'unica differenza è il bilanciamento per classe della CrossEntropy dei capelli
sulle immagini ricostruite. Dal conteggio dei5.000 esempi train, ogni classe
riceve peso N/(K*n_classe). I ricci lunghi hanno85 esempi e peso2,8011; i lunghi
lisci512 e peso0,4650; i corti laterali749 e peso0,3179. I conteggi non usano
validation, test o campioni generati. Il denominatore resta l'intero batch e le
etichette omesse restano ignorate. La distribuzione delle immagini non cambia.

Controllo senza bilanciamento, candidato con bilanciamento; in entrambi
alpha minimo0,001, lambda capelli0,03, colore0,02, altri0,01. Architettura,
teacher/giudice, didascalie parziali, rumore e inizializzazione coincidono.
Nessuna nuova attivazione, loss o testa di inferenza. GELU, MSE e CrossEntropy.

Budget per braccio:10 epoche/3.130 aggiornamenti/50.000 presentazioni;150 epoche
totali nella genealogia, che non comprende il ramo fallito della testa testuale.
AdamW lr0,0001, CPU4 thread, batch16. Vocabolario rigenerato su7.757 testi train,
129 token/capacità82. Ripresa esatta, configurazione e sorgenti verificati.

I criteri brevi e completi restano quelli dichiarati nella prova precedente.
Si controllano prima32 testi brevi e il prompt originale seed42, poi una nuova
revisione con chiave nascosta. La familiarità con modelli già visti può ridurre
la cecità dell'assistente; la revisione umana resta necessaria. Il fallimento
primario blocca la valutazione completa e ogni promozione. La demo non cambia.

Protocollo: `experiments/results/balanced-semantic-conditioning-protocol.json`.
Comando: `.venv/bin/python -u -m experiments.balanced_semantic_conditioning`.
Output: `data/runs/balanced-semantic-conditioning/`.

## Esito finale

Entrambi completano10 epoche/50.000 presentazioni. MSE validation controllo
0,011164, candidato0,011345. Score automatici barba93,75% e lunghezza78,125%
in entrambi; texture71,875% controllo e68,75% candidato. Nel prompt originale
il teacher vede ricci lunghi nel candidato, ma il giudice indipendente vede
ancora ondulati. La revisione esplorativa non vede ricci chiari in nessuna
colonna. Decisione fallita, nessuna valutazione KID/completa dopo il fallimento
primario e nessuna promozione. Il prototipo di bilanciamento è ritirato dal
codice di training; sorgenti e pesi restano nell'archivio.

L'audit riproducibile `caption-coverage-diagnostic.json` rileva zero esposizioni
alla frase originale nelle fasi di didascalie parziali. Il campionamento raro
non garantisce le combinazioni; inoltre lo stesso booleano dei sinonimi cambia
insieme barba e capelli, impedendo alcune combinazioni valide. Il fatto che
una frase non compaia non dimostra che il modello non possa comporla: questo
è un limite di copertura, non una prova causale del fallimento generativo.
