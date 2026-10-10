"""Run the actual demo CLI for a fixed panel and assemble one annotated page."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import shutil
import textwrap

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from avatar_diffusion.demo import CHECKPOINT
from avatar_diffusion.captions import tokenize
from avatar_diffusion.sample_conditional import load_model

BASE = json.loads((CHECKPOINT.parent / "sample-prompts.json").read_text())[2]["caption"]
SHORT = "a cartoon avatar with golden tan skin, auburn hair."
ROWS = [
    ("01  Riferimento", "Caption completa; nessuna modifica.", BASE),
    ("02  Colore della pelle", "golden tan skin -> deep brown skin", BASE.replace("golden tan skin", "deep brown skin")),
    ("03  Colore dei capelli", "auburn hair -> silver white hair", BASE.replace("auburn hair", "silver white hair")),
    ("04  Pettinatura", "hair in a high bun -> long straight hair", BASE.replace("hair in a high bun", "long straight hair")),
    ("05  Forma del viso", "an angular face -> a round face", BASE.replace("an angular face", "a round face")),
    ("06  Occhiali", "no glasses -> dark sunglasses", BASE.replace("no glasses", "dark sunglasses")),
    ("07  Barba", "no facial hair -> a full beard", BASE.replace("no facial hair", "a full beard")),
    ("08  Prompt breve", SHORT, SHORT),
    ("09  Parole sconosciute", "Prompt breve + astronaut nebula", SHORT[:-1] + ", astronaut nebula."),
]
SEEDS = [42, 43, 44, 45]


def main():
    _, vocabulary, _ = load_model(CHECKPOINT)
    records = []
    cache = OUT / "samples.json"
    if cache.exists():
        records = json.loads(cache.read_text())["samples"]
    for row, (title, change, prompt) in enumerate(ROWS):
        vocabulary.encode(prompt)
        for seed in SEEDS:
            if any(r["prompt"] == prompt and r["seed"] == seed for r in records):
                continue
            command = [sys.executable, "-m", "avatar_diffusion.demo", prompt, str(seed)]
            result = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
            source = Path(result.stdout.strip().splitlines()[-1])
            path = OUT / "samples" / f"row{row + 1:02d}-seed{seed}.png"
            path.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, path)
            assert Image.open(path).size == (32, 32)
            records.append(dict(row=row, title=title, change=change, prompt=prompt,
                                seed=seed, path=str(path.relative_to(ROOT)), command=[".venv/bin/python", *command[1:]],
                                unknown_tokens=[t for t in tokenize(prompt) if t not in vocabulary.token_to_id]))
            cache.write_text(json.dumps(dict(checkpoint=str(CHECKPOINT.relative_to(ROOT)),
                checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
                seeds=SEEDS, samples=records), indent=2, ensure_ascii=False) + "\n")
            print(f"{len(records)}/36: {title}, seed {seed}", flush=True)
    render(records)


def render(records):
    width, height = 1440, 2350
    page = Image.new("RGB", (width, height), "#f4f5f7")
    draw = ImageDraw.Draw(page)
    font_path = "/System/Library/Fonts/Helvetica.ttc"
    def font(size):
        return ImageFont.truetype(font_path, size)
    def line(text, x, y, size=24, fill="#233247"):
        draw.text((x, y), text, font=font(size), fill=fill)
    def wrapped(text, x, y, chars=42, size=21, spacing=29, fill="#536176"):
        for part in textwrap.wrap(text, chars):
            line(part, x, y, size, fill)
            y += spacing
        return y

    line("COME SI COMPORTA IL MODELLO", 48, 35, 42)
    line("36 generazioni reali dal comando di demo", 48, 92, 28)
    line("Prompt -> encoder del testo -> U-Net + 100 passi DDPM -> avatar 32×32", 48, 143, 24)
    line("Checkpoint: conditional-pilot-128-32x32-step8000 · 128 immagini · 8.000 aggiornamenti", 48, 183, 21)
    draw.rounded_rectangle((48, 226, 1392, 312), radius=12, fill="#e0e9f4")
    line("Leggi in orizzontale: stesso prompt, seed diversi. In verticale: stesso seed, prompt modificato.", 66, 240, 23)
    line("Le righe 02–07 cambiano una sola frase rispetto alla 01. Ogni cella è una nuova generazione.", 66, 276, 23)
    for col, seed in enumerate(SEEDS):
        line(f"SEED {seed}", 510 + col * 220, 336, 24)
    top, step = 378, 178
    for row, (title, change, _) in enumerate(ROWS):
        y = top + row * step
        draw.rounded_rectangle((48, y - 5, 1392, y + 166), radius=12, fill="#ffffff")
        line(title, 66, y + 20, 25)
        wrapped(change, 66, y + 64, chars=36, size=21)
        if row == 8:
            wrapped("astronaut e nebula diventano <unk>.", 66, y + 112, chars=38, size=18)
        for col, seed in enumerate(SEEDS):
            record = next(r for r in records if r["row"] == row and r["seed"] == seed)
            with Image.open(ROOT / record["path"]) as sample:
                image = sample.resize((160, 160), Image.Resampling.NEAREST)
            page.paste(image, (490 + col * 220, y))
    y = 2000
    line("COSA OSSERVARE", 48, y, 26)
    wrapped("Confronta ogni modifica con la prima riga: cambia l'attributo richiesto? Cambiano anche tratti che avrebbero dovuto restare uguali? Le ultime due righe esplorano prompt fuori dal formato strutturato usato in addestramento.",
            48, y + 42, chars=116, size=22, spacing=30)
    line("CAPTION COMPLETA DELLA RIGA 01", 48, 2144, 22)
    wrapped(BASE, 48, 2180, chars=145, size=17, spacing=22)
    line("Pixel ingranditi 5× senza smoothing · Nessuna selezione dei risultati · Prompt e comandi completi in samples.json", 48, 2307, 18)
    page.save(OUT / "demo-examples.png")
    print(OUT / "demo-examples.png", flush=True)


if __name__ == "__main__":
    main()
