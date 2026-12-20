"""Motor que junta TTS + sons não-verbais + ambiente em um único áudio."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from math import gcd

import numpy as np
import soundfile as sf
from scipy import signal

from . import dsp, effects, nonverbal, samples, tones
from .script import Tag, Text, parse, split_sentences
from .tts import TTSBackend, get_backend

SPEECH_RMS = 0.1  # nível interno de referência da fala


@dataclass
class Config:
    backend: str = "kokoro"
    voice: str | None = None
    speed: float = 1.0
    tone: str | None = None           # tom inicial (ver tones.py)
    tones_dir: str | None = "amostras/tons"  # pasta com <tom>.wav de referência
    sounds_dir: str | None = "amostras/sons"  # pastas <tipo>/ com gravações reais de sons não-verbais
    lang: str | None = None  # repassado ao backend (kokoro: 'p', xtts: 'pt')
    sr: int = 24000
    seed: int | None = None

    # naturalidade
    auto_breaths: bool = True        # insere respirações sozinho entre frases
    breath_every: tuple = (2.5, 6.0)  # segundos de fala entre respirações automáticas
    mouth_clicks: float = 0.3        # probabilidade de estalo de boca antes de começar a falar
    humanize: bool = True            # variações leves de velocidade/volume/pausas
    split_long: int = 22             # frases com mais palavras que isso são quebradas nas vírgulas

    # níveis (dB relativos à fala)
    breath_db: float = -14.0
    nonverbal_db: float = -4.0
    click_db: float = -20.0

    # acústica
    room: str = "quarto"
    reverb_mix: float | None = None
    ambience: str = "sala"
    ambience_db: float = -45.0
    mic: bool = True
    compress: bool = True
    phone: bool = False
    target_rms_db: float = -20.0
    lead_in: float = 0.35
    tail: float = 0.6

    backend_kwargs: dict = field(default_factory=dict)


class Renderer:
    def __init__(self, config: Config | None = None, backend: TTSBackend | None = None):
        self.cfg = config or Config()
        kw = dict(self.cfg.backend_kwargs)
        if self.cfg.lang:
            kw.setdefault("lang", self.cfg.lang)
        self.backend = backend or get_backend(self.cfg.backend, **kw)
        self.rng = np.random.default_rng(self.cfg.seed)
        self._f0: dict[str, float] = {}
        self.log: list[tuple[float, str]] = []
        self.warnings: list[str] = []
        self.bank = samples.SampleBank(self.cfg.sounds_dir, self.cfg.sr)

    # ------------------------------------------------------------------ util
    def _resample(self, a: np.ndarray, sr: int) -> np.ndarray:
        if sr == self.cfg.sr:
            return a
        g = gcd(sr, self.cfg.sr)
        return signal.resample_poly(a, self.cfg.sr // g, sr // g)

    def _silence(self, sec: float) -> np.ndarray:
        return np.zeros(max(0, int(sec * self.cfg.sr)))

    @staticmethod
    def _trim(a: np.ndarray, sr: int, thresh_db: float = -42) -> np.ndarray:
        if not len(a):
            return a
        frame = max(1, int(0.01 * sr))
        n = len(a) // frame
        if n == 0:
            return a
        e = np.sqrt(np.mean(a[: n * frame].reshape(n, frame) ** 2, axis=1))
        thr = e.max() * dsp.db_to_lin(thresh_db)
        idx = np.where(e > thr)[0]
        if not len(idx):
            return a
        s = max(0, (idx[0] - 1) * frame)
        t = min(len(a), (idx[-1] + 3) * frame)
        return a[s:t]

    # ------------------------------------------------------------------ partes
    def _speak(self, text: str, voice: str | None, speed: float, gain_db: float = 0.0) -> np.ndarray:
        rng = self.rng
        if self.cfg.humanize:
            speed *= rng.uniform(0.97, 1.03)
        a, sr = self.backend.synthesize(text, voice=voice, speed=speed)
        a = self._trim(np.asarray(a, dtype=float), sr)
        a = self._resample(a, sr)
        key = voice or "_default"
        if key not in self._f0:
            self._f0[key] = dsp.estimate_f0(a, self.cfg.sr) or 160.0
        gain = dsp.db_to_lin(gain_db + (rng.uniform(-1.2, 1.2) if self.cfg.humanize else 0.0))
        return dsp.fade(dsp.set_rms(a, SPEECH_RMS * gain), self.cfg.sr, 0.004, 0.015)

    def _nonverbal(self, name: str, arg: str | None, voice: str | None, breath_extra_db: float = 0.0) -> np.ndarray:
        f0 = self._f0.get(voice or "_default", 160.0)
        if self.bank.has(name):
            x = self.bank.get(name, self.rng, f0)
        elif name in nonverbal.SOUNDS:
            x = nonverbal.SOUNDS[name](self.cfg.sr, self.rng, f0, arg)
        else:
            raise ValueError(f"marcação desconhecida: [{name}]. Para um som novo, crie a pasta "
                             f"{self.cfg.sounds_dir}/{name}/ com gravações dele.")
        if name in ("breath", "short_breath", "deep_breath", "exhale", "gasp"):
            db = self.cfg.breath_db + breath_extra_db + (6 if name == "gasp" else 0)
        elif name in ("click", "swallow"):
            db = self.cfg.click_db
        else:
            db = self.cfg.nonverbal_db
        return x * SPEECH_RMS * dsp.db_to_lin(db)

    def _gap_after(self, sentence: str) -> float:
        r = self.rng.uniform
        s = sentence.rstrip()
        if s.endswith(("...", "…")):
            g = r(0.55, 0.9)
        elif s.endswith(("?", "!")):
            g = r(0.35, 0.6)
        elif s.endswith("."):
            g = r(0.3, 0.55)
        elif s.endswith((",", ";", ":")):
            g = r(0.12, 0.25)
        else:
            g = r(0.15, 0.3)
        return g if self.cfg.humanize else 0.4

    def _chunks(self, sentence: str) -> list[str]:
        if len(sentence.split()) <= self.cfg.split_long:
            return [sentence]
        parts, cur = [], ""
        for piece in re.split(r"(?<=[,;:])\s+", sentence):
            cur = f"{cur} {piece}".strip()
            if len(cur.split()) >= 6:
                parts.append(cur)
                cur = ""
        if cur:
            if parts:
                parts[-1] += " " + cur
            else:
                parts.append(cur)
        return parts

    # ------------------------------------------------------------------ render
    def _prepare(self, tokens):
        """Transforma marcações que o modelo produz nativamente (ex.: Bark) em texto."""
        native = getattr(self.backend, "native_tags", {}) or {}
        out = []
        for t in tokens:
            if isinstance(t, Tag) and t.name in native:
                t = Text(f" {native[t.name]} ")
            if isinstance(t, Text) and out and isinstance(out[-1], Text):
                out[-1] = Text(out[-1].text + t.text)
            else:
                out.append(t)
        return out

    def render(self, script: str) -> np.ndarray:
        cfg, rng = self.cfg, self.rng
        tokens = self._prepare(parse(script))
        parts: list[np.ndarray] = [self._silence(cfg.lead_in)]
        pos = cfg.lead_in
        voice, speed, tone = cfg.voice, cfg.speed, cfg.tone
        clones = getattr(self.backend, "supports_reference", False)

        def tone_state():
            """(voz efetiva, preset) para o tom atual."""
            p = tones.preset(tone)
            ref = tones.find_reference(cfg.tones_dir, tone, voice) if tone and clones else None
            return (ref or voice), p

        def announce_tone():
            if not tone:
                return
            ref = tones.find_reference(cfg.tones_dir, tone, voice)
            known = tones.normalize(tone) in tones.PRESETS
            if clones and not ref:
                self.warnings.append(f"tom '{tone}': sem áudio de referência em {cfg.tones_dir}/ "
                                     f"({'só ajustes de ritmo' if known else 'tom ignorado'})")
            elif not clones and not known:
                self.warnings.append(f"tom '{tone}': o backend {self.backend.name} não usa referência "
                                     "e não há preset com esse nome; tom ignorado")
            self.log.append((pos, f"tom: {tone}" + (f" (referência: {ref})" if ref and clones else "")))

        announce_tone()
        since_breath = 1e9          # segundos de fala desde a última respiração
        breathed_just_now = False
        silent_for = cfg.lead_in

        def add(a: np.ndarray, label: str):
            nonlocal pos
            self.log.append((pos, label))
            parts.append(a)
            pos += len(a) / cfg.sr

        def add_gap(sec: float):
            nonlocal silent_for
            add(self._silence(sec), f"pausa {sec:.2f}s")
            silent_for += sec

        for tok in tokens:
            if isinstance(tok, Tag):
                n = tok.name
                if n == "voice":
                    voice = tok.arg
                    announce_tone()
                elif n == "tone":
                    tone = None if not tok.arg or tones.normalize(tok.arg) == "normal" else tok.arg
                    announce_tone()
                elif n == "speed":
                    speed = float(tok.arg)
                elif n == "pause":
                    add_gap(float(tok.arg or 0.5))
                elif n == "paragraph":
                    add_gap(rng.uniform(0.4, 0.8))
                    since_breath = 1e9
                else:
                    ev, p = tone_state()
                    add(self._nonverbal(n, tok.arg, ev, p.breath_db), n)
                    if n in ("breath", "deep_breath", "sigh", "laugh", "gasp", "cough", "short_breath", "moan"):
                        since_breath, breathed_just_now = 0.0, True
                    add_gap(rng.uniform(0.06, 0.18))
                continue

            for sentence in split_sentences(tok.text):
                for chunk in self._chunks(sentence):
                    ev, p = tone_state()
                    if cfg.auto_breaths and not breathed_just_now:
                        limit = rng.uniform(*cfg.breath_every) * p.breath
                        if since_breath > limit:
                            first = since_breath > 1e8
                            depth = rng.uniform(0.85, 1.15) if first else rng.uniform(0.5, 0.95)
                            if silent_for > 0.4 and rng.random() < cfg.mouth_clicks:
                                add(self._nonverbal("click", None, ev), "estalo (auto)")
                                add_gap(rng.uniform(0.03, 0.08))
                            add(self._nonverbal("breath", str(depth), ev, p.breath_db), "respira (auto)")
                            add_gap(rng.uniform(0.04, 0.12))
                            since_breath = 0.0
                    a = self._speak(chunk, ev, speed * p.speed, p.gain_db)
                    add(a, f"fala: {chunk}")
                    dur = len(a) / cfg.sr
                    since_breath += dur
                    breathed_just_now = False
                    silent_for = 0.0
                    add_gap(self._gap_after(chunk) * p.pause)

        parts.append(self._silence(cfg.tail))
        return self._post(np.concatenate(parts))

    def _post(self, x: np.ndarray) -> np.ndarray:
        cfg, rng = self.cfg, self.rng
        if cfg.mic:
            x = effects.mic(x, cfg.sr)
        x = effects.reverb(x, cfg.sr, rng, cfg.room, cfg.reverb_mix)
        if cfg.compress:
            x = effects.compress(x, cfg.sr)
        speech_level = dsp.rms(x[np.abs(x) > 0.02 * np.max(np.abs(x))]) if np.any(x) else SPEECH_RMS
        amb = effects.ambience(len(x), cfg.sr, rng, cfg.ambience)
        x = x + amb * speech_level * dsp.db_to_lin(cfg.ambience_db)
        if cfg.phone:
            x = effects.phone(x, cfg.sr, rng)
        x = effects.normalize(x, -1.0, cfg.target_rms_db)
        return x.astype(np.float32)


def save(audio: np.ndarray, path: str, sr: int) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".wav", ".flac", ".ogg"):
        sf.write(path, audio, sr)
        return
    if not shutil.which("ffmpeg"):
        raise RuntimeError(f"para salvar {ext} é preciso ter o ffmpeg instalado (ou use .wav)")
    with tempfile.TemporaryDirectory() as d:
        tmp = os.path.join(d, "a.wav")
        sf.write(tmp, audio, sr)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", tmp, path], check=True)


def render_script(script: str, out_path: str | None = None, **config) -> np.ndarray:
    """Atalho: render_script(texto, 'saida.wav', backend='kokoro', voice='pf_dora')"""
    r = Renderer(Config(**config))
    audio = r.render(script)
    if out_path:
        save(audio, out_path, r.cfg.sr)
    return audio
