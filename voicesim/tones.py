"""Tons de voz: [tom: meloso], [tom: bravo], [tom: ironico]...

Cada tom tem duas partes:

1. **Áudio de referência** (o que mais muda o resultado). Nos backends que clonam voz (xtts, f5),
   o modelo copia o jeito de falar da referência. Procura, nesta ordem:
       <pasta_tons>/<voz>/<tom>.wav   (um conjunto de tons por falante, para diálogos)
       <pasta_tons>/<tom>.wav
   Aceita .wav, .mp3, .flac e .ogg. Para o f5, um <tom>.txt ao lado com a transcrição ajuda.
   A referência deve ser da MESMA pessoa em todos os tons, senão a voz muda junto.

2. **Ajustes de ritmo** (funcionam em qualquer backend): velocidade, pausas, frequência de
   respiração e volume. Tons sem preset usam só a referência.
"""
from __future__ import annotations

import os
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class TonePreset:
    speed: float = 1.0       # multiplica a velocidade da fala
    pause: float = 1.0       # multiplica as pausas entre frases
    breath: float = 1.0      # multiplica o intervalo entre respirações automáticas (<1 = respira mais)
    gain_db: float = 0.0     # volume da fala
    breath_db: float = 0.0   # volume das respirações


NEUTRAL = TonePreset()

PRESETS: dict[str, TonePreset] = {
    "normal": NEUTRAL,
    "meloso": TonePreset(speed=0.9, pause=1.3, breath=0.8, gain_db=-2.0, breath_db=3.0),
    "carinhoso": TonePreset(speed=0.92, pause=1.25, breath=0.85, gain_db=-2.0, breath_db=2.0),
    "sedutor": TonePreset(speed=0.88, pause=1.4, breath=0.7, gain_db=-3.0, breath_db=4.0),
    "bravo": TonePreset(speed=1.08, pause=0.7, breath=1.3, gain_db=2.5, breath_db=1.0),
    "irritado": TonePreset(speed=1.05, pause=0.8, breath=1.2, gain_db=1.5),
    "ironico": TonePreset(speed=0.95, pause=1.25, breath=1.0, gain_db=0.0),
    "debochado": TonePreset(speed=0.93, pause=1.3, breath=1.0, gain_db=0.5),
    "triste": TonePreset(speed=0.87, pause=1.45, breath=0.8, gain_db=-3.0, breath_db=2.0),
    "cansado": TonePreset(speed=0.88, pause=1.4, breath=0.75, gain_db=-2.5, breath_db=3.0),
    "animado": TonePreset(speed=1.08, pause=0.8, breath=1.1, gain_db=1.5),
    "feliz": TonePreset(speed=1.05, pause=0.9, breath=1.0, gain_db=1.0),
    "calmo": TonePreset(speed=0.93, pause=1.2, breath=1.1, gain_db=-1.0),
    "nervoso": TonePreset(speed=1.1, pause=0.75, breath=0.6, gain_db=0.5, breath_db=3.0),
    "assustado": TonePreset(speed=1.1, pause=0.8, breath=0.55, gain_db=0.5, breath_db=4.0),
    "sussurro": TonePreset(speed=0.92, pause=1.2, breath=0.9, gain_db=-6.0, breath_db=2.0),
}

ALIASES = {
    "neutro": "normal", "padrao": "normal", "default": "normal",
    "doce": "meloso", "fofo": "meloso", "manhoso": "meloso",
    "raiva": "bravo", "zangado": "bravo", "nervosa": "nervoso", "angry": "bravo",
    "ironia": "ironico", "sarcastico": "ironico", "sarcasmo": "ironico",
    "deboche": "debochado",
    "tristeza": "triste", "sad": "triste",
    "alegre": "feliz", "happy": "feliz", "empolgado": "animado",
    "tranquilo": "calmo", "medo": "assustado", "sussurrando": "sussurro", "cochicho": "sussurro",
}

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg")


def normalize(name: str) -> str:
    s = unicodedata.normalize("NFKD", name.strip().lower())
    s = "".join(c for c in s if not unicodedata.combining(c)).replace(" ", "_")
    return ALIASES.get(s, s)


def preset(name: str | None) -> TonePreset:
    return PRESETS.get(normalize(name), NEUTRAL) if name else NEUTRAL


def _voice_key(voice: str | None) -> str | None:
    if not voice:
        return None
    base = os.path.splitext(os.path.basename(voice))[0] if os.path.sep in voice or "/" in voice else voice
    return normalize(base)


def find_reference(tones_dir: str | None, tone: str | None, voice: str | None = None) -> str | None:
    """Procura o áudio de referência do tom (primeiro por falante, depois geral)."""
    if not tones_dir or not tone or not os.path.isdir(tones_dir):
        return None
    tone = normalize(tone)
    folders = []
    key = _voice_key(voice)
    if key:
        for entry in os.listdir(tones_dir):
            p = os.path.join(tones_dir, entry)
            if os.path.isdir(p) and normalize(entry) == key:
                folders.append(p)
    folders.append(tones_dir)
    for folder in folders:
        for entry in sorted(os.listdir(folder)):
            stem, ext = os.path.splitext(entry)
            if ext.lower() in AUDIO_EXTS and normalize(stem) == tone:
                return os.path.join(folder, entry)
    return None


def available(tones_dir: str | None) -> list[str]:
    """Tons com áudio de referência na pasta (inclui subpastas de falantes)."""
    found = set()
    if tones_dir and os.path.isdir(tones_dir):
        for root, _, files in os.walk(tones_dir):
            rel = os.path.relpath(root, tones_dir)
            for f in files:
                stem, ext = os.path.splitext(f)
                if ext.lower() in AUDIO_EXTS:
                    found.add(stem if rel == "." else f"{rel}/{stem}")
    return sorted(found)
