"""Pós-processamento: sala (reverb), microfone, ambiente de fundo, telefone, dinâmica."""
from __future__ import annotations

import numpy as np
from scipy import signal

from . import dsp

ROOMS = {
    # rt60 (s), mistura wet, brilho do reverb (Hz)
    "nenhuma": (0.0, 0.0, 8000),
    "estudio": (0.18, 0.06, 7000),
    "quarto": (0.35, 0.12, 5000),
    "sala": (0.55, 0.16, 4500),
    "escritorio": (0.6, 0.18, 5000),
    "banheiro": (1.1, 0.3, 7000),
    "salao": (1.8, 0.32, 3500),
}

AMBIENCES = ("silencio", "sala", "escritorio", "rua", "cafe", "carro")


def room_ir(sr: int, rng, rt60: float, brightness: float = 5000) -> np.ndarray:
    n = max(1, int(rt60 * 1.2 * sr))
    t = np.arange(n) / sr
    tail = rng.standard_normal(n) * np.exp(-6.91 * t / rt60)
    tail = dsp.lowpass(tail, brightness, sr)
    # reflexões iniciais
    for _ in range(8):
        d = int(rng.uniform(0.003, 0.03) * sr)
        if d < n:
            tail[d] += rng.uniform(0.3, 0.8) * rng.choice([-1, 1])
    tail[: int(0.002 * sr)] = 0
    return tail / (np.sqrt(np.sum(tail**2)) + 1e-9)


def reverb(x: np.ndarray, sr: int, rng, room: str = "sala", mix: float | None = None) -> np.ndarray:
    rt60, wet, bright = ROOMS.get(room, ROOMS["sala"])
    if mix is not None:
        wet = mix
    if rt60 <= 0 or wet <= 0:
        return x
    ir = room_ir(sr, rng, rt60, bright)
    w = signal.fftconvolve(x, ir)[: len(x)]
    w = dsp.set_rms(w, dsp.rms(x))
    return (1 - wet) * x + wet * w


def ambience(n: int, sr: int, rng, kind: str = "sala") -> np.ndarray:
    """Ruído de fundo com RMS = 1 (escale com o nível desejado)."""
    if kind == "silencio" or n == 0:
        return dsp.pink_noise(n, rng) * 0.05
    t = np.arange(n) / sr
    if kind == "sala":
        x = dsp.lowpass(dsp.pink_noise(n, rng), 3000, sr)
    elif kind == "escritorio":
        hvac = dsp.lowpass(dsp.brown_noise(n, rng), 600, sr)
        hum = 0.08 * (np.sin(2 * np.pi * 60 * t) + 0.5 * np.sin(2 * np.pi * 120 * t))
        x = dsp.set_rms(hvac, 1) + hum + 0.3 * dsp.lowpass(dsp.pink_noise(n, rng), 5000, sr)
    elif kind == "rua":
        rumble = dsp.set_rms(dsp.lowpass(dsp.brown_noise(n, rng), 400, sr), 1)
        swell = dsp.lowpass(rng.standard_normal(n), 0.15, sr, order=1)
        swell = 1 + 1.5 * np.clip(dsp.set_rms(swell, 1), 0, None)
        hiss = 0.25 * dsp.highpass(dsp.pink_noise(n, rng), 1500, sr)
        x = rumble * swell + hiss * swell
    elif kind == "carro":
        x = dsp.set_rms(dsp.lowpass(dsp.brown_noise(n, rng), 250, sr), 1) + 0.15 * dsp.pink_noise(n, rng)
    elif kind == "cafe":
        x = _babble(n, sr, rng) + 0.3 * dsp.lowpass(dsp.pink_noise(n, rng), 4000, sr)
        # tilintar de louça ocasional
        for _ in range(int(n / sr * 0.4)):
            i = int(rng.integers(0, max(1, n - sr // 10)))
            m = int(0.08 * sr)
            ping = np.sin(2 * np.pi * rng.uniform(2500, 5000) * np.arange(m) / sr) * np.exp(-np.arange(m) / (0.015 * sr))
            x[i : i + m] += ping[: n - i] * rng.uniform(0.3, 1.0)
    else:
        raise ValueError(f"ambiente desconhecido: {kind}. Opções: {', '.join(AMBIENCES)}")
    return dsp.set_rms(x, 1.0)


def _babble(n: int, sr: int, rng, voices: int = 8) -> np.ndarray:
    """Burburinho de vozes distantes: ruído formântico modulado na taxa silábica."""
    out = np.zeros(n)
    vowels = ["a", "e", "o", "schwa"]
    for _ in range(voices):
        f0 = rng.uniform(100, 230)
        src = dsp.glottal_source(n, sr, f0 * (1 + 0.1 * np.sin(2 * np.pi * rng.uniform(0.2, 0.6) * np.arange(n) / sr)),
                                 rng, breathiness=0.4)
        v = dsp.formants(src, dsp.VOWELS[rng.choice(vowels)], sr)
        syl = dsp.lowpass(rng.standard_normal(n), rng.uniform(3, 5), sr)
        gate = np.clip(dsp.set_rms(syl, 1), 0, None)
        phrase = np.clip(dsp.set_rms(dsp.lowpass(rng.standard_normal(n), 0.3, sr, 1), 1) + 0.3, 0, None)
        out += dsp.set_rms(v, 1) * gate * phrase * rng.uniform(0.4, 1.0)
    out = dsp.lowpass(out, 2500, sr)  # distância
    return dsp.set_rms(out, 1.0)


def mic(x: np.ndarray, sr: int, proximity: float = 0.3) -> np.ndarray:
    """Coloração de microfone: corte de graves, leve efeito de proximidade e presença."""
    y = dsp.highpass(x, 70, sr)
    if proximity > 0:
        y = y + proximity * 0.5 * dsp.lowpass(y, 250, sr)
    presence = dsp.bandpass(y, 3000, min(6000, sr * 0.45), sr)
    return y + 0.15 * presence


def compress(x: np.ndarray, sr: int, threshold_db: float = -22, ratio: float = 2.5,
             attack: float = 0.008, release: float = 0.15) -> np.ndarray:
    env = np.abs(x)
    a_att = np.exp(-1 / (attack * sr))
    a_rel = np.exp(-1 / (release * sr))
    # seguidor de envelope de pico (atack rápido / release lento) aproximado por dois filtros
    fast = signal.lfilter([1 - a_att], [1, -a_att], env)
    slow = signal.lfilter([1 - a_rel], [1, -a_rel], env)
    e = np.maximum(fast, slow) + 1e-9
    level_db = 20 * np.log10(e)
    over = np.maximum(0, level_db - threshold_db)
    gain_db = -over * (1 - 1 / ratio)
    return x * 10 ** (gain_db / 20)


def soft_clip(x: np.ndarray, drive: float = 1.0) -> np.ndarray:
    return np.tanh(x * drive) / np.tanh(drive)


def phone(x: np.ndarray, sr: int, rng) -> np.ndarray:
    """Simula ligação telefônica (banda estreita 8 kHz, mu-law, leve distorção)."""
    from math import gcd

    y = dsp.bandpass(x, 300, 3400, sr, order=4)
    g = gcd(sr, 8000)
    low = signal.resample_poly(y, 8000 // g, sr // g)
    peak = np.max(np.abs(low)) + 1e-9
    low = low / peak
    mu = 255.0
    q = np.sign(low) * np.log1p(mu * np.abs(low)) / np.log1p(mu)
    q = np.round(q * 127) / 127
    low = np.sign(q) * (np.expm1(np.abs(q) * np.log1p(mu)) / mu)
    low = soft_clip(low * peak, 1.5)
    up = signal.resample_poly(low, sr // g, 8000 // g)[: len(x)]
    up = dsp.bandpass(up, 300, 3400, sr, order=2)
    return up + 0.003 * dsp.pink_noise(len(up), rng)


def normalize(x: np.ndarray, peak_db: float = -1.0, target_rms_db: float | None = -20.0) -> np.ndarray:
    if target_rms_db is not None:
        x = dsp.set_rms(x, dsp.db_to_lin(target_rms_db))
    p = np.max(np.abs(x)) + 1e-12
    lim = dsp.db_to_lin(peak_db)
    if p > lim:  # limitador suave: linear até 80% do teto, depois satura sem passar dele
        y, k = x / lim, 0.8
        a = np.abs(y)
        y = np.where(a > k, np.sign(y) * (k + (1 - k) * np.tanh((a - k) / (1 - k))), y)
        x = y * lim
    return x
