# Esperimento Colab: GELU, 5.000 immagini, 100 epoche

La run parte da zero con U-Net e Transformer attuali, GELU, Softmax nell'attention
e sola loss MSE sul rumore. Batch 16, AdamW 2e-4, seed 42, immagini 32×32 e 100
passi di diffusione. Non introduce nuove loss, CFG o modifiche alle caption.

Sono previsti 313 batch per epoca: 312 batch da 16 e uno da 8. Quindi 31.300
aggiornamenti e 500.000 immagini elaborate corrispondono esattamente a 100 epoche.
Il riferimento GELU precedente usa 1.024 immagini, 32.000 aggiornamenti e 512.000
immagini elaborate. Anche il backend cambia, da CPU a CUDA: il confronto non isola
perfettamente il solo effetto della dimensione del dataset.

La selezione congelata contiene esclusivamente immagini del train, include le
precedenti 1.024 e copre tutte le 75 coppie colore–forma osservate nel train.
Il vocabolario viene rigenerato esclusivamente dalle caption dei 7.757 esempi del
training split. Validation, test e OOD non contribuiscono al vocabolario. Gli ID
di validation rimangono invariati; test e OOD non sono usati per scegliere il modello.

## Avvio

Aprire `notebooks/gelu_5000_colab.ipynb` in Google Colab, scegliere un runtime GPU,
autorizzare il collegamento a Google Drive ed eseguire le celle in ordine.
La cella di caricamento richiede `gelu-5000-colab-bundle.zip`, generato localmente
in `data/runs/colab-gelu-5000-package/`. Il pacchetto contiene sorgenti congelati,
immagini originali selezionate, metadati del train, validation, vocabolario,
riferimento GELU, giudice GELU e pesi Inception per il confronto KID.
Non include repository Git, credenziali o dati di test/OOD.

Il dataset viene estratto nel disco locale `/content` del runtime. Checkpoint,
configurazione, log e risultati vengono salvati sotto:

`/content/drive/MyDrive/avatar-diffusion/gelu-5000-100epochs/`

La GPU assegnata e le versioni effettive vengono registrate: il notebook usa il
PyTorch CUDA presente nel runtime, senza sostituirlo con il wheel macOS del progetto.
Training in float32, senza AMP o TF32, attention matematica e operazioni deterministiche.
Il notebook non acquista risorse né avvia upgrade a pagamento.

## Checkpoint e ripresa

Checkpoint atomico ogni epoca; validazione e quattro campioni ogni dieci epoche.
Alla riapertura il pacchetto viene recuperato da Drive e il training riprende dal
checkpoint solo se sorgenti, dati, vocabolario, configurazione, ambiente e GPU
corrispondono. I controlli del trainer non vengono indeboliti e nessun checkpoint
CPU viene convertito per riprendere su GPU.

Se cambia l'ambiente Colab, la ripresa viene rifiutata esplicitamente. Il notebook
non aggira il controllo e non sovrascrive la run per ricominciare da zero.
Un'interruzione può perdere gli aggiornamenti successivi all'ultima epoca salvata.
La riesecuzione dopo il completamento non avvia ulteriori epoche.

## Valutazione

Le celle finali confrontano il checkpoint finale a 31.300 aggiornamenti con il
GELU 1024/32k su 512 prompt di validation per KID e 16 prompt × 8 seed per il
controllo degli attributi, con lo stesso giudice GELU congelato. Prima di
interpretare le metriche semantiche devono corrispondere esattamente prompt,
seed e target delle modifiche. La capacità del giudice di riconoscere le forme
rimane limitata: accuratezza di validation 63,26%.

I controlli ereditati comprendono non-regressione KID (+0,01), margine di −5 punti
per successo degli edit del colore e accuratezza del colore originale, revisione
visiva di preservazione e i 32 casi di prompt brevi/capelli/barba congelati nel
protocollo. Gli intervalli sono appaiati per prompt; una singola run non misura
la variabilità fra seed di training. Una MSE inferiore non sostituisce questi controlli.
Questo protocollo non modifica il checkpoint selezionato per la demo; nessuna promozione automatica.

## Run avviata

Notebook: https://colab.research.google.com/drive/1XceMyRi5e39yHoqoN5x34JUMNAIPjRGQ

Runtime osservato: Tesla T4, PyTorch 2.11.0+cu130, CUDA 13.0. Il riferimento
GELU precedente è stato addestrato su CPU con PyTorch 2.14. Anche la versione di
PyTorch differisce: non attribuire automaticamente le differenze misurate ai soli dati.

Il widget `files.upload()` ha dato un errore JavaScript. Il pacchetto è stato
caricato direttamente nella cartella Drive della run. La cella di setup lo ha
recuperato da Drive, verificato con SHA-256 ed estratto senza modificare i sorgenti
o il protocollo. I primi aggiornamenti e i file di checkpoint su Drive sono verificati.
Le celle di valutazione sono accodate dopo il training; mantenere aperto il notebook.
