> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Esperimento sulla loss di colore

Due training da zero, ciascuno con gli stessi 5.000 esempi corretti, 100 epoche,
31.300 aggiornamenti, seed 42 e GPU Colab. Il controllo usa MSE sul rumore;
il candidato usa `MSE + 0.01 * mean(alpha_bar_t * CrossEntropy)`.
La CE è calcolata sul colore del volto richiesto dalla caption completa, tramite
la ricostruzione `x0_hat = (x_t - sqrt(1-alpha_bar_t)*epsilon_hat)/sqrt(alpha_bar_t)`,
limitata a [-1,1]. Il peso alpha-bar attenua i casi molto rumorosi. Queste sono
scelte sperimentali congelate, senza ricerca del peso sui risultati di validation.

Il teacher riusa la CNN GELU del progetto, allenata soltanto sul colore dei
5.000 esempi di train con seed 314159 per dieci epoche. La testa della forma
rimane inutilizzata. Si usa l'ultima epoca, senza selezione su validation.
Una accuracy del colore su validation inferiore al 90% interrompe l'esperimento.
Durante il training della diffusione pesi e statistiche BatchNorm del teacher
sono congelati; il gradiente attraversa il teacher fino all'immagine ricostruita.

Il giudice di valutazione è il precedente `inputs/probe-gelu.pt`, con pesi,
seed e obiettivo distinti dal teacher. Questa separazione non elimina la possibilità
che le immagini sfruttino scorciatoie condivise dai classificatori.
Il confronto usa KID su 512 prompt e attributi su 16 prompt × 8 seed, con richieste
appaiate identiche. Il protocollo definisce miglioramento colore di almeno cinque
punti con intervallo appaiato positivo, non-regressione degli altri controlli,
diversità e qualità. La forma resta un proxy debole (accuracy 63,26%).

Il runner è `experiments/color_conditioning.py`; il protocollo è
`experiments/results/color-conditioning-protocol.json`. Il pacchetto overlay
viene estratto sopra una **copia separata** del bundle congelato precedente.
Non modifica il notebook, i sorgenti o i checkpoint della run storica.
Checkpoint, log, teacher e risultati vanno in
`MyDrive/avatar-diffusion/color-conditioning-5000/`.
Controlli stretti su sorgenti, dati, ambiente e GPU restano attivi per la ripresa.
La demo non cambia. I 32 casi brevi/capelli/barba e la preservazione visiva
richiedono revisione prima di qualsiasi proposta di promozione.

La formula di ricostruzione segue il [DDPM originale](https://arxiv.org/abs/2006.11239).
Il congelamento conserva il gradiente rispetto agli input secondo
[PyTorch autograd](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial).

## Notebook preparato

Notebook: https://colab.research.google.com/drive/1cIAxE4dKsH6T5OjqG1c91G6bwdpxg4A2

T4 assegnata, PyTorch 2.11.0+cu130, CUDA 13.0. Pacchetto overlay e notebook
caricati nella cartella `MyDrive/avatar-diffusion`. L'esecuzione si è fermata
all'autorizzazione del mount Drive: la revisione automatica ha rifiutato il click
su «Continua» per l'ampiezza dei permessi richiesti. Teacher e training non ancora
avviati. La precedente sessione completata è stata terminata per liberare lo slot GPU;
checkpoint e risultati precedenti restano salvati su Drive.

Verifica locale: 119 test passati, compresi gradienti della CE, pesi e statistiche
BatchNorm congelati, inizializzazione identica del generatore e ripresa esatta
con modello, ottimizzatore, RNG e campioni uguali al training senza interruzioni.

Drive autorizzato dall’utente e montato. Preflight superato; teacher in training (prime quattro epoche verificate). Il training del generatore segue solo se il teacher supera il gate congelato.

Teacher: dieci epoche completate e gate del 90% superato. Avvio del controllo verificato, validation iniziale MSE 1,215346. Il candidato con loss aggiuntiva e le valutazioni seguono in sequenza nella stessa esecuzione.

Il 17 ottobre, dopo lo sblocco della quota e la nuova autorizzazione Drive, il candidato è ripreso dal checkpoint81 con gli stessi sorgenti e ambiente compatibile. Verificato aggiornamento25666, epoca82 (410.000 presentazioni), sulla T4. Il controllo completato è stato riconosciuto senza ripetere il training.
