"""Sons não-verbais sintetizados proceduralmente.

Todos retornam um array float (mono) com RMS relativo a 1.0 = "nível de fala".
O motor depois escala pelo nível de fala real e pelos ganhos de configuração.
Cada chamada é aleatorizada (duração, timbre, envelope) para nunca soar repetida.
"""
from __future__ import annotations

import numpy as np

from . import dsp


def _n(sec: float, sr: int) -> int:
    return max(1, int(sec * sr))


def breath_in(sr: int, rng: np.random.Generator, depth: float = 1.0, nasal: float | None = None) -> np.ndarray:
    """Inspiração. depth: 0.4 (respiração curta) .. 1.6 (respiração funda)."""
    dur = rng.uniform(0.28, 0.45) * (0.6 + 0.5 * depth)
    n = _n(dur, sr)
    nasal = rng.uniform(0.0, 0.6) if nasal is None else nasal
    src = 0.7 * dsp.pink_noise(n, rng) + 0.3 * dsp.white_noise(n, rng)
    # trato oral aberto: turbulência com ressonâncias largas
    oral = dsp.formants(src, [(rng.uniform(900, 1400), 600, 0), (rng.uniform(2200, 2900), 900, -4),
                              (rng.uniform(4000, 5200), 1500, -9)], sr)
    # componente nasal: mais escuro
    nas = dsp.formants(src, [(rng.uniform(450, 700), 300, 0), (rng.uniform(1800, 2400), 600, -10)], sr)
    hiss = dsp.highpass(src, 5000, sr) * 0.12
    x = dsp.set_rms(oral, 1) * (1 - nasal) + dsp.set_rms(nas, 1) * nasal + hiss
    # a inspiração "abre" ao longo do tempo: brilho aumenta
    bright = dsp.highpass(x, 2500, sr)
    x = x + bright * np.linspace(-0.3, 0.5, n)
    x = dsp.lowpass(x, rng.uniform(6000, 8000), sr)  # perda natural de agudos
    env = dsp.envelope(n, attack=rng.uniform(0.55, 0.8), a_shape=1.6, r_shape=0.9)
    x = x * env * dsp.slow_modulation(n, sr, rng, rate_hz=8, depth=0.18)
    x = dsp.fade(x, sr, 0.01, 0.02)
    return dsp.set_rms(x, 0.9 * depth ** 0.5) * (np.max(env) if n else 1)


def breath_out(sr: int, rng: np.random.Generator, depth: float = 1.0) -> np.ndarray:
    """Expiração suave (geralmente mais escura e mais baixa que a inspiração)."""
    dur = rng.uniform(0.35, 0.6) * (0.6 + 0.5 * depth)
    n = _n(dur, sr)
    src = dsp.white_noise(n, rng)
    x = dsp.formants(src, [(rng.uniform(500, 800), 400, 0), (rng.uniform(1300, 1800), 600, -6),
                           (rng.uniform(2600, 3200), 900, -14)], sr)
    x = dsp.lowpass(x, 5000, sr)
    env = dsp.envelope(n, attack=rng.uniform(0.12, 0.25), a_shape=1.2, r_shape=1.8)
    x = x * env * dsp.slow_modulation(n, sr, rng, 6, 0.15)
    return dsp.set_rms(dsp.fade(x, sr), 0.55 * depth ** 0.5)


def _voiced(n, sr, rng, f0_curve, vowel="a", breathiness=0.3, jitter=0.015, shimmer=0.1):
    src = dsp.glottal_source(n, sr, f0_curve, rng, jitter=jitter, shimmer=shimmer, breathiness=breathiness)
    return dsp.formants(src, dsp.VOWELS[vowel], sr)


def sigh(sr: int, rng: np.random.Generator, f0: float = 150.0) -> np.ndarray:
    """Suspiro: inspiração funda + expiração longa, soprada, com voz descendente."""
    inh = breath_in(sr, rng, depth=1.5)
    gap = np.zeros(_n(rng.uniform(0.05, 0.15), sr))
    dur = rng.uniform(0.8, 1.3)
    n = _n(dur, sr)
    f0c = dsp.time_curve(n, [(0, f0 * 1.15), (0.3, f0 * 1.0), (1, f0 * 0.72)])
    voiced = _voiced(n, sr, rng, f0c, vowel=rng.choice(["a", "schwa"]), breathiness=1.6)
    noise = dsp.lowpass(dsp.formants(dsp.pink_noise(n, rng), dsp.VOWELS["h"], sr), 6000, sr)
    voicing = dsp.time_curve(n, [(0, 0.0), (0.15, 0.5), (0.5, 0.35), (1, 0.0)])
    x = dsp.set_rms(noise, 1) * (1 - 0.6 * voicing) + dsp.set_rms(voiced, 1) * voicing
    x = x * dsp.envelope(n, attack=0.15, a_shape=1.0, r_shape=1.6)
    exh = dsp.set_rms(dsp.fade(x, sr, 0.01, 0.05), 0.7)
    return np.concatenate([inh, gap, exh])


def laugh(sr: int, rng: np.random.Generator, f0: float = 150.0, intensity: float = 1.0) -> np.ndarray:
    """Risada: sequência de sílabas "ha" sopradas com tom descendente e inspiração no fim."""
    n_syl = int(rng.integers(3, 6) + round(intensity))
    base = f0 * rng.uniform(1.2, 1.45) * (0.9 + 0.15 * intensity)
    parts = []
    for i in range(n_syl):
        frac = i / max(1, n_syl - 1)
        syl_dur = rng.uniform(0.09, 0.14) * (1 + 0.3 * frac)
        n = _n(syl_dur, sr)
        p0 = base * (1 - 0.25 * frac) * rng.uniform(0.95, 1.05)
        f0c = dsp.time_curve(n, [(0, p0 * 1.05), (1, p0 * 0.88)])
        v = _voiced(n, sr, rng, f0c, vowel="a", breathiness=0.5 + 0.8 * frac)
        asp = dsp.formants(dsp.white_noise(n, rng), dsp.VOWELS["h"], sr)
        # "h" aspirado no começo da sílaba
        vcurve = dsp.time_curve(n, [(0, 0.1), (0.3, 1.0), (1, 0.7)])
        s = dsp.set_rms(v, 1) * vcurve + 0.5 * dsp.set_rms(asp, 1) * (1.2 - vcurve)
        s = s * dsp.envelope(n, attack=0.3, a_shape=1.0, r_shape=1.3)
        amp = (1 - 0.45 * frac) * rng.uniform(0.85, 1.1) * intensity ** 0.5
        parts.append(dsp.set_rms(s, amp))
        parts.append(np.zeros(_n(rng.uniform(0.05, 0.09) * (1 + 0.5 * frac), sr)))
    parts.append(np.zeros(_n(0.06, sr)))
    parts.append(breath_in(sr, rng, depth=1.2) * 0.8)
    return np.concatenate(parts)


def chuckle(sr: int, rng: np.random.Generator, f0: float = 150.0) -> np.ndarray:
    """Riso contido pelo nariz ("hm-hm")."""
    parts = []
    for i in range(int(rng.integers(2, 4))):
        n = _n(rng.uniform(0.07, 0.12), sr)
        p = f0 * rng.uniform(1.0, 1.2) * (1 - 0.1 * i)
        v = _voiced(n, sr, rng, p, vowel="m", breathiness=0.9)
        noise = dsp.formants(dsp.white_noise(n, rng), [(600, 400, 0), (2000, 800, -8)], sr)
        s = (dsp.set_rms(v, 1) * 0.6 + dsp.set_rms(noise, 1) * 0.6) * dsp.envelope(n, 0.2, 1.0, 1.5)
        parts += [dsp.set_rms(s, 0.6 * (1 - 0.2 * i)), np.zeros(_n(rng.uniform(0.06, 0.1), sr))]
    return np.concatenate(parts)


def hum(sr: int, rng: np.random.Generator, f0: float = 150.0, kind: str = "hmm") -> np.ndarray:
    """Hesitação/concordância com a boca fechada: 'hmm' (pensativo) ou 'uhum' (sim)."""
    if kind == "uhum":
        out = []
        for contour, d in ((1.0, 0.16), (1.25, 0.22)):
            n = _n(d * rng.uniform(0.9, 1.15), sr)
            f0c = dsp.time_curve(n, [(0, f0 * contour * 0.95), (1, f0 * contour * 1.05)])
            v = _voiced(n, sr, rng, f0c, vowel="m", breathiness=0.2)
            out += [dsp.set_rms(v * dsp.envelope(n, 0.25, 1.0, 1.0), 0.6), np.zeros(_n(0.05, sr))]
        return np.concatenate(out)
    n = _n(rng.uniform(0.45, 0.8), sr)
    f0c = dsp.time_curve(n, [(0, f0 * 1.05), (0.5, f0 * 0.98), (1, f0 * 0.9)])
    v = _voiced(n, sr, rng, f0c, vowel="m", breathiness=0.2)
    v = v * dsp.envelope(n, attack=0.2, a_shape=0.8, r_shape=1.2)
    return dsp.set_rms(dsp.fade(v, sr, 0.02, 0.04), 0.6)


def moan(sr: int, rng: np.random.Generator, f0: float = 150.0) -> np.ndarray:
    """Gemido: vogal soprada e sustentada, com o tom subindo e descendo devagar.

    A versão sintetizada é aproximada; com gravações em amostras/sons/gemido/ o resultado é muito melhor.
    """
    n = _n(rng.uniform(0.6, 1.1), sr)
    peak = rng.uniform(1.05, 1.2)
    f0c = dsp.time_curve(n, [(0, f0 * 0.95), (0.35, f0 * peak), (1, f0 * 0.8)])
    f0c = f0c * (1 + 0.015 * np.sin(2 * np.pi * rng.uniform(4, 6) * np.arange(n) / sr))
    v = _voiced(n, sr, rng, f0c, vowel=str(rng.choice(["a", "schwa", "o"])), breathiness=0.9)
    noise = dsp.lowpass(dsp.formants(dsp.pink_noise(n, rng), dsp.VOWELS["h"], sr), 6000, sr)
    voicing = dsp.time_curve(n, [(0, 0.2), (0.25, 0.85), (0.8, 0.7), (1, 0.2)])
    x = dsp.set_rms(v, 1) * voicing + 0.5 * dsp.set_rms(noise, 1) * (1.1 - voicing)
    x = x * dsp.envelope(n, attack=0.3, a_shape=0.9, r_shape=1.4)
    return dsp.set_rms(dsp.fade(x, sr, 0.02, 0.06), 0.7)


def mouth_click(sr: int, rng: np.random.Generator, count: int | None = None) -> np.ndarray:
    """Estalo de lábios / língua (o som de abrir a boca antes de falar)."""
    count = int(rng.integers(1, 3)) if count is None else count
    out = []
    for _ in range(count):
        n = _n(rng.uniform(0.012, 0.025), sr)
        imp = np.zeros(n)
        imp[0] = 1.0
        imp[1:4] += rng.standard_normal(3) * 0.3
        c = dsp.formants(imp, [(rng.uniform(1200, 2000), 250, 0), (rng.uniform(2800, 4200), 400, -3),
                               (rng.uniform(5500, 7000), 900, -8)], sr)
        c *= np.exp(-np.arange(n) / (sr * rng.uniform(0.0015, 0.004)))
        out += [dsp.set_rms(c, 0.5), np.zeros(_n(rng.uniform(0.03, 0.09), sr))]
    return np.concatenate(out)


def swallow(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Engolir saliva: clique úmido + 'tump' grave."""
    click = mouth_click(sr, rng, count=1)
    n = _n(0.08, sr)
    thump = dsp.lowpass(dsp.white_noise(n, rng), 220, sr, order=4)
    thump *= dsp.envelope(n, 0.15, 1.0, 2.5)
    gurgle = dsp.bandpass(dsp.white_noise(_n(0.05, sr), rng), 300, 1200, sr) * dsp.envelope(_n(0.05, sr), 0.4)
    return np.concatenate([click, np.zeros(_n(0.04, sr)), dsp.set_rms(thump, 0.5),
                           dsp.set_rms(gurgle, 0.15)])


def cough(sr: int, rng: np.random.Generator, f0: float = 150.0, count: int | None = None) -> np.ndarray:
    """Tosse: inspiração + explosão(ões) glótica(s)."""
    count = int(rng.integers(1, 3)) if count is None else count
    parts = [breath_in(sr, rng, depth=1.1), np.zeros(_n(0.04, sr))]
    for i in range(count):
        n = _n(rng.uniform(0.16, 0.26), sr)
        burst = dsp.formants(dsp.white_noise(n, rng), [(rng.uniform(500, 900), 400, 0),
                                                        (rng.uniform(1600, 2400), 700, -3),
                                                        (3500, 1200, -8)], sr)
        f0c = dsp.time_curve(n, [(0, f0 * 1.6), (1, f0 * 1.0)])
        v = _voiced(n, sr, rng, f0c, vowel="schwa", breathiness=1.0, jitter=0.05, shimmer=0.3)
        vc = dsp.time_curve(n, [(0, 0.0), (0.15, 0.6), (1, 0.1)])
        s = dsp.set_rms(burst, 1) * (1 - 0.4 * vc) + dsp.set_rms(v, 1) * vc
        s = s * dsp.envelope(n, attack=0.04, a_shape=0.5, r_shape=2.2)
        parts += [dsp.set_rms(s, 1.2 * (1 - 0.25 * i)), np.zeros(_n(rng.uniform(0.12, 0.22), sr))]
    return np.concatenate(parts)


def throat_clear(sr: int, rng: np.random.Generator, f0: float = 150.0) -> np.ndarray:
    """Pigarro: ruído áspero, voz rouca de baixo tom."""
    n = _n(rng.uniform(0.35, 0.5), sr)
    f0c = dsp.time_curve(n, [(0, f0 * 0.7), (0.6, f0 * 0.85), (1, f0 * 0.6)])
    v = _voiced(n, sr, rng, f0c, vowel="schwa", breathiness=0.8, jitter=0.08, shimmer=0.4)
    rasp = dsp.bandpass(dsp.white_noise(n, rng), 300, 2500, sr) * dsp.slow_modulation(n, sr, rng, 40, 0.8)
    s = dsp.set_rms(v, 1) * 0.7 + dsp.set_rms(rasp, 1) * 0.7
    s = s * dsp.envelope(n, 0.3, 1.0, 1.0)
    return dsp.set_rms(dsp.fade(s, sr, 0.01, 0.03), 0.7)


def gasp(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Susto: inspiração rápida e forte."""
    x = breath_in(sr, rng, depth=1.6, nasal=0.0)
    # comprime no tempo para ficar abrupto
    idx = np.linspace(0, len(x) - 1, int(len(x) * 0.55))
    y = np.interp(idx, np.arange(len(x)), x)
    return dsp.set_rms(y, 1.0)


SOUNDS = {
    "breath": lambda sr, rng, f0, arg: breath_in(sr, rng, depth=float(arg) if arg else rng.uniform(0.8, 1.1)),
    "short_breath": lambda sr, rng, f0, arg: breath_in(sr, rng, depth=0.45),
    "deep_breath": lambda sr, rng, f0, arg: np.concatenate(
        [breath_in(sr, rng, 1.6), np.zeros(int(0.25 * sr)), breath_out(sr, rng, 1.3)]),
    "exhale": lambda sr, rng, f0, arg: breath_out(sr, rng, float(arg) if arg else 1.0),
    "sigh": lambda sr, rng, f0, arg: sigh(sr, rng, f0),
    "laugh": lambda sr, rng, f0, arg: laugh(sr, rng, f0, float(arg) if arg else 1.0),
    "chuckle": lambda sr, rng, f0, arg: chuckle(sr, rng, f0),
    "hmm": lambda sr, rng, f0, arg: hum(sr, rng, f0, "hmm"),
    "uhum": lambda sr, rng, f0, arg: hum(sr, rng, f0, "uhum"),
    "click": lambda sr, rng, f0, arg: mouth_click(sr, rng),
    "swallow": lambda sr, rng, f0, arg: swallow(sr, rng),
    "cough": lambda sr, rng, f0, arg: cough(sr, rng, f0),
    "throat": lambda sr, rng, f0, arg: throat_clear(sr, rng, f0),
    "gasp": lambda sr, rng, f0, arg: gasp(sr, rng),
    "moan": lambda sr, rng, f0, arg: moan(sr, rng, f0),
}
