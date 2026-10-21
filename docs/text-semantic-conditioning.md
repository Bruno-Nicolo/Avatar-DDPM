> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# CrossEntropy ausiliaria sul testo

La prova sui pesi delle loss migliora colore e KID ma non risolve il prompt
originale sui ricci. Due diagnostiche con encoder congelato misurano quanto
l'identità dei capelli sia leggibile da una classificazione lineare: la media
dei token validi ottiene 60,1% sulle didascalie complete e 28,6% sulle brevi con
alias, con 0% sulla classe ricci lunghi negli otto casi train riservati. Il
classificatore è fit su altri 420 testi train bilanciati; nessuna immagine
validation/test è usata. Questo suggerisce una difficoltà di trasferimento
tra lunghezze, ma non prova che la cross-attention perda la stessa informazione.

Il nuovo confronto mantiene i pesi iniziali del candidato a 130 epoche, i
5.000 esempi, le didascalie parziali, GELU e tutte le loss sulle immagini.
Aggiunge una testa lineare 64→21, solo durante il training, sulla media dei
token validi. CrossEntropy usa pesi inversi alle frequenze dei 5.000 esempi e
ignora i capelli omessi dal testo. Il controllo ha coefficiente 0; il candidato
0,01. Entrambi possiedono la stessa testa iniziale. Il generatore e il testo
di inferenza restano quelli richiesti; la testa non serve al campionamento.

Budget fisso: 10 epoche / 3.130 aggiornamenti / 50.000 presentazioni per braccio,
140 epoche totali nella genealogia. AdamW lr0,0001, CPU4 thread, batch16. Il
vocabolario è rigenerato dai soli 7.757 testi train: 129 token, capacità82.
Checkpoint, optimizer e RNG includono la testa per una ripresa esatta; il test
confronta anche i suoi pesi tra training continuo e interrotto.

La prima valutazione usa i 32 testi brevi congelati, il prompt originale seed42
e una nuova revisione cieca. Per passare servono almeno +10 punti sulla texture,
barba/lunghezza entro −5 punti e ricci lunghi riconosciuti da entrambi i
classificatori nel caso originale, oltre ai criteri visivi dichiarati. Solo
se questi controlli primari passano si eseguono i confronti completi dei sei
attributi e KID su 512 prompt validation. Un fallimento primario non permette
la promozione; non si cercano checkpoint intermedi. La demo resta invariata.

Protocollo: `experiments/results/text-semantic-conditioning-protocol.json`.
Comando: `.venv/bin/python -u -m experiments.text_semantic_conditioning`.
Output: `data/runs/text-semantic-conditioning/`.

## Esito della prova

Entrambi i bracci completano 3.130 aggiornamenti / 50.000 presentazioni. MSE
validation: controllo 0,011718, candidato 0,012086. CrossEntropy testuale finale:
3,074 nel controllo, 0,202 nel candidato. Sul prompt originale la testa
supervisionata assegna 75,94% ai ricci lunghi, ma l'immagine continua a essere
classificata come capelli lunghi ondulati da teacher e giudice. Il riconoscimento
testuale appreso non basta quindi a risolvere la generazione.

Sul pannello automatico breve peggiorano barba (90,63%→81,25%), lunghezza
(81,25%→75,00%) e texture (50,00%→31,25%). La revisione cieca dell'assistente
fallisce il caso originale e il miglioramento medio richiesto; la valutazione
umana resta pendente. Il controllo completo dei sei attributi e KID non viene
eseguito, come dichiarato per il fallimento dei controlli primari. Nessuna
promozione e nessuna modifica della demo.

Una diagnostica distinta, senza fitting, sui pesi a130 epoche e32 immagini
train misura il gradiente della CE capelli rispetto alle feature testuali.
Il rapporto fra gradiente CE pesata e gradiente MSE è 0,87/1,70/3,04/1,34/0,097
ai timestep20/40/60/80/99. All'ultimo timestep nessuna delle32 ricostruzioni
conserva la classe corretta e l'82,25% dei pixel è soggetto al clamp. È un indizio
per studiare la supervisione ai livelli di rumore alti, non una prova che
rimuovere la pesatura alpha sia sicuro: senza pesatura il gradiente sarebbe
molto maggiore. Sorgenti e risultati sono in `analysis-scripts/` e
`noise-gradient-diagnostic.json` nella cartella della prova.

Il prototipo non è adottato: sorgenti, test e coordinatore originali sono
conservati in `frozen-completed-experiment.zip` e in
`analysis-scripts/retired-prototype/`. Sono stati rimossi dal percorso di
training corrente. Il comando sopra documenta l'esecuzione storica; per
riprodurla servono le sorgenti congelate, senza indebolire i controlli di hash.
