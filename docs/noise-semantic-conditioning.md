> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Supervisione semantica al rumore alto

Il confronto con CrossEntropy ausiliaria sul testo è fallito: riconoscere
l'etichetta dei ricci nelle feature testuali non ha corretto l'immagine. Il
prototipo è archiviato e rimosso dal percorso di training.

La diagnostica senza fitting sui pesi a130 epoche misura, su32 immagini train,
un rapporto fra gradiente CE capelli e gradiente MSE di0,097 al timestep99,
contro0,87–3,04 ai timestep20–60. Al99 la pesatura alpha è0,00002039 e le
ricostruzioni non conservano nessuna delle32 classi corrette. Il clamp coinvolge
l'82,25% dei pixel. Questo sostiene una verifica mirata della supervisione
al rumore alto; non giustifica eliminare del tutto la pesatura, né dimostra
che il classificatore sia affidabile su tali ricostruzioni.

I due bracci tornano agli stessi pesi del candidato a130 epoche con qualità e
colore migliori nella prova precedente, senza ereditare la testa testuale
fallita. Identici5.000 esempi, didascalie parziali, teacher/giudice, GELU,
MSE e sei CrossEntropy sulle immagini. L'unica variazione è il peso temporale:
controllo alpha_bar_t; candidato max(alpha_bar_t,0,001). I coefficienti per
attributo restano0,02 colore,0,03 capelli,0,01 gli altri. La modifica lascia
invariati i timestep0–79; al99 moltiplica il gradiente CE per circa49,04, con
rapporto capelli/MSE previsto4,77 nella diagnostica. Non aggiunge moduli,
funzioni di attivazione o famiglie di loss.

Budget fisso per braccio:10 epoche,3.130 aggiornamenti,50.000 presentazioni,
140 epoche totali nella genealogia. AdamW lr0,0001, CPU4 thread, batch16.
Vocabolario rigenerato dai7.757 testi train:129 token, capacità82. Controlli
esatti su sorgenti, parent, dati, ambiente e ripresa; nessun prompt riscritto.

Prima si valutano i32 testi brevi e il caso originale seed42, con revisione
cieca nuova. Sono richiesti almeno+10 punti sulla texture, barba/lunghezza entro
−5 punti e ricci lunghi riconosciuti da entrambi i classificatori nel caso
originale, oltre ai criteri visivi. Solo dopo il superamento di entrambi i
controlli primari si valutano sei attributi e KID appaiato su512 prompt.
Il fallimento non consente promozione o ricerca di checkpoint intermedi.
La demo resta invariata.

Protocollo: `experiments/results/noise-semantic-conditioning-protocol.json`.
Comando: `.venv/bin/python -u -m experiments.noise_semantic_conditioning`.
Output: `data/runs/noise-semantic-conditioning/`.

## Risultato finale

Entrambi i bracci completano10 epoche/50.000 presentazioni. MSE validation
0,011718→0,011379. Gli score automatici brevi restano90,625% barba e81,25%
lunghezza, mentre texture50%→59,375% (+9,375 punti, sotto i10 dichiarati).
Il caso originale seed42 rimane capelli lunghi ondulati per entrambi i
classificatori. La decisione prospettica è fallita; KID e controllo completo
dei sei attributi non vengono eseguiti secondo la regola primaria dichiarata.
Un MSE migliore non dimostra qualità visiva migliore.

La revisione esplorativa dell'assistente non vede ricci chiari nel caso
originale. La chiave delle colonne viene aperta dopo le valutazioni, ma il
controllo ha pesi e immagini identici a una prova già osservata: riconoscerlo
può compromettere la cecità nonostante una nuova permutazione. Non trattare
questa revisione come validazione umana indipendente. Preservazione visiva
completa e revisione umana restano pendenti; la demo è invariata.

`protocol-description-clarification.json` corregge solo due descrizioni
inherited del protocollo: il parent reale è a130 epoche, non120; cambia il
sorgente della loss di training, mentre l'architettura di inferenza resta
identica. Hash originali, budget, checkpoint e criteri non vengono alterati.
Sorgenti e risultati sono archiviati in `frozen-completed-experiment.zip`.
