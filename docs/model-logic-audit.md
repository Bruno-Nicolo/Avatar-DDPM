> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Audit logico del modello — 9 ottobre 2026

L'audit non ha individuato un errore bloccante nella catena di apprendimento dei
checkpoint attuali. Ha riprodotto e corretto due controlli mancanti nel
comparatore degli esperimenti. Questo esito riguarda i percorsi verificati:
non costituisce una garanzia che ogni possibile input o esperimento sia corretto.
Non sono stati aggiornati pesi, architettura, sampler o checkpoint della demo.

## Correzioni verificate

`experiments.compare_ablation.compare` confrontava i target numerici ma non il
contenuto delle tre caption. Due richieste differenti potevano quindi apparire
come un confronto appaiato dello stesso modello. Ora le caption devono essere
identiche. L'esperimento che cambia intenzionalmente lo stile delle caption usa
`--caption-intervention`; questa scelta è registrata nel risultato e non elimina
i controlli su ID, target e seed.

Il comparatore controllava anche che le liste dei seed dichiarati coincidessero,
ma non che ogni prompt contenesse una riga per ciascun seed. Ora richiede il
prodotto completo prompt × seed, senza duplicati, e un `next_seed` appartenente
al pannello dichiarato.

Entrambe le falle sono state riprodotte con test falliti prima della correzione:

```sh
.venv/bin/python -m unittest discover -s tests -p test_ablation_comparison.py -q
```

Dopo la correzione passano i 14 test del comparatore e tutti i **79 test** della
suite. Il confronto a 512 immagini e quello CFG guidance 2 sono stati ricalcolati:
metriche, intervalli e controlli coincidono esattamente con quelli salvati.
Entrambi restano respinti. Il wrapper a 512 immagini controllava già le caption;
i due pannelli contenevano già tutti i seed previsti.

## Diffusione e campionamento

`tests/test_diffusion_math.py` confronta noising, alpha cumulative, varianza e
coefficienti posteriori con equazioni calcolate separatamente in float64 per
21, 25, 100 e 1.000 timestep. Un denoiser oracolo verifica tutti i 100 stati della
catena inversa e lo stato finale del generatore casuale. Il risultato ricostruisce
l'immagine nota entro 1e-5. Non viene aggiunto rumore al passo finale.

La precomputazione corrente è float32: con 1.000 timestep la sottrazione
`1-alpha_bar` al primo passo causa un errore relativo di circa 1,66e-4 in un
coefficiente. La tolleranza del test tiene conto di questo arrotondamento; non è
un errore di formula e non spiega i risultati dei checkpoint a 100 timestep.
Il sampler di produzione resta invariato, così le valutazioni salvate continuano
a riferirsi allo stesso codice numerico.

Il riferimento matematico è [Ho et al., DDPM](https://arxiv.org/abs/2006.11239).
L'audit verifica direttamente le equazioni, non soltanto l'assenza di eccezioni.

## Dati e condizionamento nei pesi reali

Il comando seguente verifica il modello della demo e il candidato a 512 immagini:

```sh
.venv/bin/python -m experiments.audit_model_logic \
  --checkpoint checkpoints/conditional-pilot-128-32x32-step8000/checkpoint.pt \
  --checkpoint checkpoints/conditional-stratified-512-32x32-step8000/checkpoint.pt \
  --output data/runs/model-logic-audit.json
```

Il [risultato congelato](../experiments/results/model-logic-audit.json) registra
hash dei checkpoint, hash dell'auditor e i 16 ID di validation usati. Verifica:

- manifest e sorgenti di training corrispondono alle impronte nei checkpoint;
- le caption codificate corrispondono ai CSV della stessa immagine;
- train e validation sono disgiunti; nessun token di training è `<unk>`;
- i gradienti sono finiti e raggiungono embedding, posizioni, entrambi i blocchi
  Transformer e cross-attention; il gradiente dell'embedding PAD resta zero;
- train e inference producono predizioni equivalenti entro la tolleranza numerica;
- nessuna immagine normalizzata è duplicata tra i 629 ID dell'unione dei due
  training subset e i 969 ID di validation. Non sono aperti file di test/OOD.

Le caption corrette producono meno errore delle caption rimescolate in tutti i
sei timestep controllati (0, 10, 30, 50, 70, 99), in entrambi i modelli. A t=30:

| Checkpoint | MSE testo corretto | MSE testo rimescolato |
|---|---:|---:|
| 128 immagini | 0,01483 | 0,02295 |
| 512 immagini | 0,01246 | 0,01891 |

Il percorso del testo funziona e contiene informazione appresa. Questo controllo
non dimostra la correttezza semantica di ogni attributo generato: per quella
restano necessari gli interventi appaiati e le metriche indipendenti.

La capacità di 82 token è corretta. Il massimo osservato nei rispettivi training
subset è però 78 e 79: le ultime posizioni apprese non ricevono esempi validi.
Il test sul prompt massimo dimostra il supporto numerico, non la qualità
semantica di combinazioni mai osservate. Analogamente, parole libere assenti dal
vocabolario diventano `<unk>`; i risultati documentati riguardano caption
strutturate inglesi. Il giudice della forma resta sensibile alla fotometria.

## Prossimo confronto consigliato

Riprendere il candidato a 512 immagini da 8.000 a **16.000 aggiornamenti**, senza
cambiare dati, caption, modello, loss o learning rate. È un esperimento sulla
durata, non una correzione di un bug dimostrato. Il controllo per l'effetto della
durata è lo stesso checkpoint a 512 immagini a 8.000 step; la demo resta il
riferimento per la scelta del prodotto.

Prima della ripresa, fissare il criterio specifico: KID migliore del candidato
512/8k con intervallo appaiato negativo, senza regressioni semantiche oltre i
margini già definiti. Il guadagno di colore già ottenuto non richiede di aggiungere
altri cinque punti per dimostrare un miglioramento della qualità. Per sostituire
la demo occorre poi verificare il compromesso complessivo anche rispetto al suo
checkpoint, con prompt e target identici. Il gate storico centrato sul guadagno
di colore non va reinterpretato dopo aver visto i risultati.

Il budget proposto porta il candidato a 500 epoche; il modello attuale della demo
ne ha viste 1.000 sul proprio sottoinsieme. Non si assume che eguagliare le epoche
sia necessario né che più training risolva la qualità. La scelta di verificare
prima il compute è coerente con i risultati di scaling di
[Nichol e Dhariwal](https://arxiv.org/abs/2102.09672), ma il beneficio su questo
modello resta da misurare. Nessun nuovo training è stato avviato durante l'audit.
