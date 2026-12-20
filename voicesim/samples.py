"""Banco de sons reais + extrator automático.

Banco
-----
Pastas em `amostras/sons/<tipo>/` com gravações (.wav/.mp3/.flac/.ogg). A marcação `[tipo]` do roteiro
sorteia uma delas no lugar do som sintetizado. O nome da pasta pode ser qualquer sinônimo aceito
(`respira`, `suspiro`, `risada`...) ou um tipo novo (`gemido`, `beijo`, `bocejo`...), que passa a valer
como marcação.

Para não soar repetido, cada uso varia levemente o volume e a duração, evita repetir a última amostra e,
em sons com voz (gemido, risada, hmm...), ajusta o tom ao da voz que está falando.

Extrator
--------
`extract()` recorta de um áudio qualquer:
  * respirações (trechos audíveis sem voz entre as falas) -> pasta `respira/`
  * sons vocais curtos e isolados (gemidos, "hmm", risadinhas, mas também palavras soltas) -> `_revisar/`,
    para você ouvir e mover para a pasta certa.
"""
from __future__ import annotations

import os
from math import gcd

import numpy as np
import soundfile as sf
from scipy import signal

from . import dsp
from .tones import AUDIO_EXTS

VOICED_TYPES = {"sigh", "laugh", "chuckle", "hmm", "uhum", "moan", "cough", "throat"}


def _canonical(folder: str) -> str:
    from .script import _LOOKUP, _norm

    key = _norm(folder)
    return _LOOKUP.get(key, key)


def load_mono(path: str, sr: int) -> np.ndarray:
    try:
        x, file_sr = sf.read(path, dtype="float64", always_2d=True)
    except Exception:  # mp3 e outros formatos via ffmpeg
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            tmp = os.path.join(d, "a.wav")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path, "-ac", "1", tmp], check=True)
            x, file_sr = sf.read(tmp, dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if file_sr != sr:
        g = gcd(file_sr, sr)
        x = signal.resample_poly(x, sr // g, file_sr // g)
    return x


def _speed(x: np.ndarray, factor: float) -> np.ndarray:
    """Muda velocidade e tom juntos (como acelerar uma fita). factor > 1 = mais agudo e curto."""
    if abs(factor - 1) < 1e-3 or len(x) < 4:
        return x
    n = max(2, int(round(len(x) / factor)))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)


class SampleBank:
    def __init__(self, root: str | None, sr: int):
        self.root, self.sr = root, sr
        self.paths: dict[str, list[str]] = {}
        self._cache: dict[str, tuple[np.ndarray, float | None]] = {}
        self._last: dict[str, str] = {}
        if root and os.path.isdir(root):
            for entry in sorted(os.listdir(root)):
                folder = os.path.join(root, entry)
                if not os.path.isdir(folder) or entry.startswith(("_", ".")):
                    continue
                files = [os.path.join(folder, f) for f in sorted(os.listdir(folder))
                         if os.path.splitext(f)[1].lower() in AUDIO_EXTS]
                if files:
                    self.paths.setdefault(_canonical(entry), []).extend(files)

    def has(self, name: str) -> bool:
        return name in self.paths

    def types(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.paths.items()}

    def _load(self, path: str):
        if path not in self._cache:
            x = load_mono(path, self.sr)
            x = x - np.mean(x)
            self._cache[path] = (x, dsp.estimate_f0(x, self.sr, 80, 600))
        return self._cache[path]

    def get(self, name: str, rng: np.random.Generator, target_f0: float | None = None) -> np.ndarray:
        options = self.paths[name]
        if len(options) > 1 and name in self._last:
            options = [p for p in options if p != self._last[name]]
        path = options[int(rng.integers(len(options)))]
        self._last[name] = path
        x, f0 = self._load(path)
        factor = rng.uniform(0.97, 1.03)
        if name in VOICED_TYPES and f0 and target_f0:
            # aproxima o tom do som ao da voz (no máximo ±4 semitons, para não soar artificial)
            factor *= float(np.clip(target_f0 / f0, 2 ** (-4 / 12), 2 ** (4 / 12)))
        y = _speed(x, factor)
        y = dsp.fade(y, self.sr, 0.008, 0.02)
        return dsp.set_rms(y, 0.8) * dsp.db_to_lin(rng.uniform(-1.5, 1.5))


# --------------------------------------------------------------------------------------- extrator
def _features(x: np.ndarray, sr: int, win: float = 0.025, hop: float = 0.01):
    w, h = int(win * sr), int(hop * sr)
    n = max(0, 1 + (len(x) - w) // h)
    idx = np.arange(w)[None, :] + h * np.arange(n)[:, None]
    fr = x[idx] * np.hanning(w)
    e = 10 * np.log10(np.mean(fr**2, axis=1) + 1e-12)
    spec = np.abs(np.fft.rfft(fr, axis=1)) + 1e-9
    freqs = np.fft.rfftfreq(w, 1 / sr)
    cent = (spec * freqs).sum(1) / spec.sum(1)
    # voicing: pico da autocorrelação normalizada na faixa 70-500 Hz
    ac = np.fft.irfft(spec**2, axis=1)
    ac = ac / (ac[:, :1] + 1e-12)
    voicing = ac[:, int(sr / 500): int(sr / 70)].max(axis=1)
    return e, cent, voicing, h


def _runs(mask: np.ndarray):
    out, start = [], None
    for i, m in enumerate(np.append(mask, False)):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    return out


def _dilate(mask: np.ndarray, k: int) -> np.ndarray:
    return np.convolve(mask.astype(float), np.ones(2 * k + 1), "same") > 0 if k > 0 else mask


def extract(path: str, out_root: str, sr: int = 24000, min_breath: float = 0.18,
            max_isolated_voice: float = 1.2) -> list[tuple[str, float, float, str]]:
    """Recorta respirações e sons vocais isolados de `path`. Devolve [(tipo, início, fim, arquivo)]."""
    x = load_mono(path, sr)
    e, cent, voicing, hop = _features(x, sr)
    if not len(e):
        return []
    ref = np.percentile(e, 98)
    rel = e - ref
    voiced = (voicing > 0.45) & (rel > -35)
    for a, b in _runs(voiced):  # picos isolados de periodicidade dentro de respiração não são voz
        if b - a < 4:
            voiced[a:b] = False
    speech = _dilate(voiced, int(0.12 * sr / hop))     # absorve consoantes (s, f, x) coladas na fala
    audible = rel > -50
    results = []
    stem = os.path.splitext(os.path.basename(path))[0]

    def save(kind: str, a: int, b: int):
        pad = int(0.04 * sr / hop)
        a2, b2 = max(0, a - pad), min(len(e), b + pad)
        s, t = a2 * hop, min(len(x), b2 * hop + int(0.025 * sr))
        clip = dsp.fade(x[s:t], sr, 0.01, 0.02)
        folder = os.path.join(out_root, kind)
        os.makedirs(folder, exist_ok=True)
        name = os.path.join(folder, f"{stem}_{s / sr:06.2f}s.wav")
        sf.write(name, clip.astype(np.float32), sr)
        results.append((kind, s / sr, t / sr, name))

    # 1) respirações: audível, sem voz, fora da fala, não muito aguda (descarta "sss")
    for a, b in _runs(audible & ~speech):
        dur = (b - a) * hop / sr
        if dur >= min_breath and np.mean(cent[a:b]) < 5500 and np.mean(voicing[a:b]) < 0.4 \
                and np.max(rel[a:b]) > -42:
            save("respira", a, b)

    # 2) sons vocais curtos e isolados (cercados de silêncio/respiração): gemidos, "hmm", risadas...
    voiced_runs = _runs(_dilate(voiced, int(0.04 * sr / hop)))
    gap = int(0.25 * sr / hop)
    for i, (a, b) in enumerate(voiced_runs):
        dur = (b - a) * hop / sr
        before = a - (voiced_runs[i - 1][1] if i else -10**9)
        after = (voiced_runs[i + 1][0] if i + 1 < len(voiced_runs) else 10**9) - b
        if 0.15 <= dur <= max_isolated_voice and before >= gap and after >= gap:
            save("_revisar", a, b)
    return results
