"""Blocos básicos de DSP: ruídos, filtros, envelopes, fonte glotal."""
from __future__ import annotations

import numpy as np
from scipy import signal


def db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12)) if len(x) else 0.0


def set_rms(x: np.ndarray, target: float) -> np.ndarray:
    r = rms(x)
    return x * (target / r) if r > 1e-9 else x


def white_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n)


def colored_noise(n: int, rng: np.random.Generator, exponent: float = 1.0) -> np.ndarray:
    """Ruído 1/f^exponent (1 = rosa, 2 = marrom), normalizado em RMS=1."""
    if n <= 0:
        return np.zeros(0)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec), dtype=float)
    f[0] = 1.0
    spec /= f ** (exponent / 2.0)
    x = np.fft.irfft(spec, n)
    return set_rms(x, 1.0)


def pink_noise(n, rng):
    return colored_noise(n, rng, 1.0)


def brown_noise(n, rng):
    return colored_noise(n, rng, 2.0)


def _sos(kind: str, freq, sr: int, order: int = 2):
    nyq = sr / 2.0
    if isinstance(freq, (list, tuple)):
        lo, hi = max(10.0, freq[0]), min(nyq * 0.98, freq[1])
        return signal.butter(order, [lo, hi], btype=kind, fs=sr, output="sos")
    return signal.butter(order, min(freq, nyq * 0.98), btype=kind, fs=sr, output="sos")


def bandpass(x, lo, hi, sr, order=2):
    return signal.sosfilt(_sos("bandpass", (lo, hi), sr, order), x)


def highpass(x, f, sr, order=2):
    return signal.sosfilt(_sos("highpass", f, sr, order), x)


def lowpass(x, f, sr, order=2):
    return signal.sosfilt(_sos("lowpass", f, sr, order), x)


def resonator(x: np.ndarray, freq: float, bw: float, sr: int) -> np.ndarray:
    """Ressonador de 2 polos (formante) com ganho unitário aproximado no pico."""
    freq = min(freq, sr * 0.45)
    r = np.exp(-np.pi * bw / sr)
    theta = 2 * np.pi * freq / sr
    a = [1.0, -2 * r * np.cos(theta), r * r]
    b = [(1 - r) * np.sqrt(1 - 2 * r * np.cos(2 * theta) + r * r)]
    return signal.lfilter(b, a, x)


def formants(x: np.ndarray, spec, sr: int) -> np.ndarray:
    """Banco paralelo de formantes. spec = [(freq, banda, ganho_db), ...]"""
    out = np.zeros_like(x)
    for f, bw, g in spec:
        out += db_to_lin(g) * resonator(x, f, bw, sr)
    return out


# Formantes aproximados (Hz, largura de banda, ganho dB)
VOWELS = {
    "a": [(800, 90, 0), (1250, 110, -4), (2600, 160, -14), (3500, 250, -22)],
    "e": [(450, 70, 0), (1900, 120, -8), (2600, 160, -14), (3500, 250, -22)],
    "o": [(480, 80, 0), (850, 100, -4), (2500, 160, -18), (3400, 250, -26)],
    "schwa": [(550, 90, 0), (1500, 120, -6), (2500, 160, -16), (3500, 250, -24)],
    "m": [(260, 60, 0), (1100, 200, -20), (2300, 250, -26)],
    "h": [(700, 300, 0), (1500, 400, -3), (2600, 500, -8), (4200, 800, -14)],
}


def envelope(n: int, attack: float = 0.4, a_shape: float = 1.5, r_shape: float = 1.2) -> np.ndarray:
    """Envelope suave assimétrico; `attack` é a posição (0..1) do pico."""
    if n <= 1:
        return np.ones(max(n, 0))
    t = np.linspace(0, 1, n)
    attack = float(np.clip(attack, 0.02, 0.98))
    env = np.where(
        t < attack,
        (t / attack) ** a_shape,
        ((1 - t) / (1 - attack)) ** r_shape,
    )
    return env


def fade(x: np.ndarray, sr: int, fin: float = 0.005, fout: float = 0.01) -> np.ndarray:
    x = x.copy()
    ni, no = min(len(x), int(fin * sr)), min(len(x), int(fout * sr))
    if ni:
        x[:ni] *= np.linspace(0, 1, ni)
    if no:
        x[-no:] *= np.linspace(1, 0, no)
    return x


def slow_modulation(n: int, sr: int, rng, rate_hz: float = 6.0, depth: float = 0.2) -> np.ndarray:
    """Modulação aleatória lenta (turbulência / instabilidade natural)."""
    m = lowpass(rng.standard_normal(n), rate_hz, sr, order=2)
    m = set_rms(m, 1.0) if n > 10 else m
    return 1.0 + depth * np.clip(m, -2.5, 2.5)


def glottal_source(
    n: int,
    sr: int,
    f0: np.ndarray | float,
    rng: np.random.Generator,
    jitter: float = 0.012,
    shimmer: float = 0.08,
    open_quotient: float = 0.6,
    breathiness: float = 0.15,
) -> np.ndarray:
    """Trem de pulsos glotais (Rosenberg) com jitter/shimmer + aspiração.

    f0 pode ser constante ou uma curva por amostra.
    """
    if n <= 0:
        return np.zeros(0)
    f0c = np.full(n, float(f0)) if np.isscalar(f0) else np.asarray(f0, float)
    out = np.zeros(n + int(sr / 50))
    t = 0.0
    while t < n:
        cur = max(40.0, f0c[min(int(t), n - 1)])
        period = sr / cur * (1.0 + jitter * rng.standard_normal())
        L = max(4, int(period))
        tp = max(2, int(open_quotient * L * 0.66))
        tn = max(1, int(open_quotient * L * 0.34))
        k1 = np.arange(tp)
        k2 = np.arange(tn)
        pulse = np.concatenate([0.5 * (1 - np.cos(np.pi * k1 / tp)), np.cos(np.pi * k2 / (2 * tn))])
        amp = max(0.2, 1.0 + shimmer * rng.standard_normal())
        i = int(t)
        out[i : i + len(pulse)] += amp * pulse[: len(out) - i]
        t += period
    out = out[:n]
    src = np.diff(out, prepend=0.0)  # radiação labial
    src = set_rms(src, 1.0)
    if breathiness > 0:
        asp = highpass(white_noise(n, rng), 1000, sr) * (0.6 + 0.4 * set_rms(np.abs(out), 1.0))
        src = src + breathiness * set_rms(asp, 1.0)
    return src


def time_curve(n: int, points) -> np.ndarray:
    """Curva linear por partes: points = [(pos 0..1, valor), ...]"""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return np.interp(np.linspace(0, 1, max(n, 1)), xs, ys)


def estimate_f0(x: np.ndarray, sr: int, fmin: float = 70, fmax: float = 400) -> float | None:
    """Estimativa simples da frequência fundamental mediana (autocorrelação)."""
    if len(x) < sr * 0.2:
        return None
    frame, hop = int(0.04 * sr), int(0.02 * sr)
    lag_min, lag_max = int(sr / fmax), int(sr / fmin)
    level = rms(x)
    vals = []
    for s in range(0, len(x) - frame, hop):
        fr = x[s : s + frame]
        if rms(fr) < 0.5 * level:
            continue
        fr = fr - fr.mean()
        ac = np.correlate(fr, fr, "full")[frame - 1 :]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        seg = ac[lag_min:lag_max]
        if not len(seg):
            continue
        lag = int(np.argmax(seg)) + lag_min
        if ac[lag] > 0.45:
            vals.append(sr / lag)
    return float(np.median(vals)) if len(vals) >= 3 else None
