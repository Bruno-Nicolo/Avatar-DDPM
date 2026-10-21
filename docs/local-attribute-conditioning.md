> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

> Primo tentativo chiuso con qualificazione fallita. I sorgenti storici sono nel relativo archivio; il runner attuale esegue la [nuova prova spaziale](local-attribute-conditioning-spatial.md). I comandi sottostanti descrivono il tentativo storico.

# Loss di conditioning su più attributi, training locale

Il confronto parte da zero su CPU, con gli stessi 5.000 esempi corretti e lo
stesso vocabolario rigenerato dalle 7.757 caption di train. Entrambe le run usano
seed42, batch16, 31.300 aggiornamenti, 100 epoche, 500.000 presentazioni, AdamW2e-4,
GELU e architettura originale. Nessuna conversione o ripresa dei checkpoint CUDA.

Si confrontano la loss MSE + CE sul solo colore e MSE + CE sugli attributi
qualificati. Ogni CE ha peso0,01 e viene moltiplicata per alpha-bar del timestep.
La ricostruzione viene limitata a [-1,1] prima del classificatore congelato.
Le categorie riguardano colore e forma del volto, acconciatura, colore dei capelli,
barba/baffi e occhiali. Varianti con caption identiche condividono il target;
il colore dei capelli non è supervisionato nei soggetti calvi.
La loss non introduce funzioni oltre MSE e CrossEntropy studiate a lezione.

## Qualificazione prima del training

Teacher e giudice indipendente hanno seed314159 e271828, pesi separati e la stessa
famiglia CNN. Sono allenati solo sulle 5.000 immagini reali di train, per venti
epoche fisse ciascuno, con CrossEntropy pesata per la frequenza delle classi.
Validation non seleziona epoche o pesi e non fornisce gradienti.

Il colore richiede accuracy90% e macro recall85%; gli altri attributi accuracy85%
e macro recall75%. Ogni classe deve essere rappresentata nella validation.
Un attributo entra nella loss e nel confronto automatico soltanto se entrambi i
classificatori superano la soglia congelata. Occorrono colore e almeno due attributi
aggiuntivi, altrimenti la pipeline si ferma con `qualification_failed` senza
abbassare le soglie. Le accuracy per classe rimangono nel report: la qualificazione
non significa che tutte le varianti siano riconosciute senza errori.

## Backend e ripresa

Il Mac M1 con8GB supporta MPS. Il benchmark sintetico misura0,053s per aggiornamento
su Metal e0,156s su CPU con la precedente loss di colore. Il successivo test di
ripresa esatta della nuova loss su Metal fallisce il confronto tensoriale.
La causa non è stata determinata; non sono state indebolite le tolleranze.
Il medesimo test passa su CPU, scelta esplicitamente per questo esperimento.

I pixel32×32 vengono memorizzati in RAM con le identiche trasformazioni originali
(circa61MB per le 5.000 immagini). Checkpoint del classificatore ogni epoca;
checkpoint del generatore ogni313 aggiornamenti, validazione ogni3.130.
La ripresa confronta sorgenti, dati, vocabolario, ambiente, optimizer e RNG;
nessun fallback o migrazione. La suite locale contiene124 test passati.

Avvio dalla radice del progetto:

```sh
caffeinate -i .venv/bin/python -u -m experiments.local_attribute_conditioning > data/runs/local-attribute-conditioning/run.log 2>&1
```

`caffeinate -i` impedisce la sospensione per inattività durante il processo.
Il Mac deve restare acceso e il coperchio aperto; lo schermo può spegnersi.
Il processo non usa Colab e non crea un nuovo monitor periodico.
La stessa invocazione riprende gli stadi di training interrotti compatibili;
valutazioni parziali non vengono sovrascritte automaticamente.

Stato e log: `data/runs/local-attribute-conditioning/status.json` e `run.log`.
Un errore viene registrato nello stato `failed`. Il protocollo congelato è
`experiments/results/local-attribute-conditioning-protocol.json`.

## Valutazione e preferenza per il controllo

Si misurano gli edit dei singoli attributi su16 prompt×8seed, accuracy originale,
preservazione delle predizioni degli attributi non modificati e variazione fra seed,
con il giudice che non fornisce gradienti alla diffusione. Gli edit sono appaiati
su richieste testuali effettive identiche e non introducono coppie colore/forma OOD.
KID usa lo stesso pannello di512 prompt di validation. Tutte le misure di
preservazione del classificatore sono proxy, non verdetti visivi.

La nuova accettazione richiede guadagno medio degli edit non-colore di almeno10punti,
miglioramento con intervallo appaiato positivo su almeno due attributi non-colore,
non-inferiorità del colore entro5punti, preservazione media entro10punti e almeno80%
della variazione fra seed del controllo. Si tollera un delta KID fino a+0,02
come soglia operativa iniziale, più larga del precedente+0,01 in base alla preferenza
espressa dall'utente per il controllo. Il peggioramento effettivo va sempre riportato;
una soglia numerica passata non dimostra assenza di degrado visivo.

Si salvano anche i32 prompt brevi/capelli/barba esatti con seed0,1,7,42, senza
riscrivere il testo di inferenza. Pannello e richieste sono salvati per revisione
visiva successiva; il training a caption complete non risolve automaticamente
le combinazioni di prompt brevi. Un solo seed di training e la famiglia di
classificatori condivisa limitano le conclusioni. Nessuna promozione automatica,
nessuna modifica alla demo o alle decisioni fallite degli esperimenti precedenti.
