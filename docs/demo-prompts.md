# Prompt completi per la demo

La demo usa il candidato GELU con didascalie generiche su 5.000 immagini,
scelto esplicitamente dall’utente dopo il confronto completato.
Checkpoint: `checkpoints/generic-caption-conditioning-pilot/candidate/checkpoint.pt`.
Rispetto alla precedente demo semantica migliora il KID (0,02563 → 0,02164) e
il controllo dei capelli lunghi sui nuovi prompt brevi (34,4% → 84,4%). Sulle
richieste complete perde accuratezza su forma del viso e barba; barba e occhiali
restano visivamente incerti. La scelta non annulla i fallimenti sperimentali.
Vedi il [confronto e i limiti](generic-caption-conditioning.md).
Questi testi contengono tutti i 18 attributi, nel formato usato nel training.
Ogni prompt è stato verificato nel vocabolario del checkpoint: nessuna parola
sconosciuta e lunghezza entro gli 82 token. Aderenza visiva da verificare: il modello
non garantisce il rispetto di ogni attributo.

Usa lo stesso seed per confrontare i primi tre casi. Il secondo cambia soltanto
la barba; il terzo soltanto la descrizione dei capelli rispetto al primo.

## 1. Ricci lunghi e barba

Volto rotondo, barba piena, ricci lunghi castano scuro, occhi blu e occhiali con montatura nera. Token: 74/82, inclusi BOS/EOS.

```sh
.venv/bin/python -m avatar_diffusion.demo \
  "a cartoon avatar with a medium length chin, level eyes, visible eyelashes, defined eyelids, high arched eyebrows, bold eyebrow strokes, thick eyebrows, medium width eyebrows, blue eyes, medium eyebrow spacing, level eye slant, fair beige skin, a round face, a full beard, thin framed glasses, black glasses frames, long tight curls, dark brown hair." 42
```

## 2. Stesso avatar senza barba

Cambia solo la richiesta sulla barba; mantieni seed 42 per confrontarla con la prima. Token: 74/82, inclusi BOS/EOS.

```sh
.venv/bin/python -m avatar_diffusion.demo \
  "a cartoon avatar with a medium length chin, level eyes, visible eyelashes, defined eyelids, high arched eyebrows, bold eyebrow strokes, thick eyebrows, medium width eyebrows, blue eyes, medium eyebrow spacing, level eye slant, fair beige skin, a round face, no facial hair, thin framed glasses, black glasses frames, long tight curls, dark brown hair." 42
```

## 3. Stesso avatar con ricci corti

Cambia solo la descrizione dei capelli rispetto alla prima descrizione. Token: 74/82, inclusi BOS/EOS.

```sh
.venv/bin/python -m avatar_diffusion.demo \
  "a cartoon avatar with a medium length chin, level eyes, visible eyelashes, defined eyelids, high arched eyebrows, bold eyebrow strokes, thick eyebrows, medium width eyebrows, blue eyes, medium eyebrow spacing, level eye slant, fair beige skin, a round face, a full beard, thin framed glasses, black glasses frames, short curly hair, dark brown hair." 42
```

## 4. Capelli lisci e pelle scura

Volto ovale, pelle scura, barba corta e capelli lisci lunghi. Token: 73/82, inclusi BOS/EOS.

```sh
.venv/bin/python -m avatar_diffusion.demo \
  "a cartoon avatar with a medium length chin, level eyes, visible eyelashes, defined eyelids, high arched eyebrows, bold eyebrow strokes, thick eyebrows, medium width eyebrows, green eyes, medium eyebrow spacing, level eye slant, deep brown skin, an oval face, a short beard, round wire glasses, gray glasses frames, long straight hair, black hair." 42
```
