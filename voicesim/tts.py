"""Backends de texto-para-fala. Todos devolvem (audio float32 mono, sample_rate).

Os imports pesados são feitos sob demanda, então só é preciso instalar o backend usado.

| backend | qualidade | offline | GPU | observações |
|---------|-----------|---------|-----|-------------|
| xtts    | ★★★★★     | sim     | recomendada | clona voz a partir de um .wav de 6-30 s |
| bark    | ★★★★☆     | sim     | recomendada | gera risadas/suspiros nativos; mais lento e imprevisível |
| kokoro  | ★★★★☆     | sim     | não  | leve e rápido; vozes pt-BR: pf_dora, pm_alex, pm_santa |
| edge    | ★★★★☆     | não     | não  | vozes neurais da Microsoft (pt-BR-FranciscaNeural, pt-BR-AntonioNeural...) |
| espeak  | ★☆☆☆☆     | sim     | não  | robótico; útil para testar o pipeline |
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf


class TTSBackend:
    name = "base"
    default_voice: str | None = None
    # tags do roteiro que o modelo sabe produzir sozinho (tag interna -> texto do modelo)
    native_tags: dict[str, str] = {}

    def synthesize(self, text: str, voice: str | None = None, speed: float = 1.0) -> tuple[np.ndarray, int]:
        raise NotImplementedError


def _to_mono_float(a) -> np.ndarray:
    try:  # torch.Tensor
        a = a.detach().cpu().numpy()
    except AttributeError:
        pass
    a = np.asarray(a, dtype=np.float32)
    if a.ndim > 1:
        a = a.mean(axis=-1 if a.shape[-1] < a.shape[0] else 0)
    return a


class EspeakBackend(TTSBackend):
    name = "espeak"
    default_voice = "pt-br"

    def __init__(self, **_):
        self.exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not self.exe:
            raise RuntimeError("espeak-ng não encontrado (apt install espeak-ng / brew install espeak-ng)")

    def synthesize(self, text, voice=None, speed=1.0):
        wpm = str(int(165 * speed))
        out = subprocess.run([self.exe, "-v", voice or self.default_voice, "-s", wpm, "--stdout", text],
                             check=True, capture_output=True).stdout
        a, sr = sf.read(io.BytesIO(out), dtype="float32")
        return _to_mono_float(a), sr


class KokoroBackend(TTSBackend):
    name = "kokoro"
    default_voice = "pf_dora"

    def __init__(self, lang: str = "p", device: str | None = None, **_):
        from kokoro import KPipeline  # pip install kokoro

        self.pipe = KPipeline(lang_code=lang, device=device) if device else KPipeline(lang_code=lang)

    def synthesize(self, text, voice=None, speed=1.0):
        chunks = [_to_mono_float(audio) for _, _, audio in self.pipe(text, voice=voice or self.default_voice,
                                                                     speed=speed)]
        return (np.concatenate(chunks) if chunks else np.zeros(1, np.float32)), 24000


class XTTSBackend(TTSBackend):
    name = "xtts"
    default_voice = "Ana Florence"

    def __init__(self, lang: str = "pt", device: str | None = None, **_):
        from TTS.api import TTS  # pip install coqui-tts

        self.lang = lang
        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
        if device is None:
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        self.tts.to(device)
        self.sr = self.tts.synthesizer.output_sample_rate

    def synthesize(self, text, voice=None, speed=1.0):
        voice = voice or self.default_voice
        kw = {"speaker_wav": voice} if os.path.isfile(voice) else {"speaker": voice}
        wav = self.tts.tts(text=text, language=self.lang, speed=speed, **kw)
        return _to_mono_float(wav), self.sr


class BarkBackend(TTSBackend):
    name = "bark"
    default_voice = "v2/pt_speaker_3"
    native_tags = {
        "laugh": "[laughs]",
        "chuckle": "[laughter]",
        "sigh": "[sighs]",
        "throat": "[clears throat]",
        "gasp": "[gasps]",
    }

    def __init__(self, **_):
        from bark import SAMPLE_RATE, generate_audio, preload_models

        preload_models()
        self._gen, self.sr = generate_audio, SAMPLE_RATE

    def synthesize(self, text, voice=None, speed=1.0):
        return _to_mono_float(self._gen(text, history_prompt=voice or self.default_voice)), self.sr


class EdgeBackend(TTSBackend):
    name = "edge"
    default_voice = "pt-BR-FranciscaNeural"

    def __init__(self, **_):
        import edge_tts  # noqa: F401  (pip install edge-tts)

        if not shutil.which("ffmpeg"):
            raise RuntimeError("o backend edge precisa do ffmpeg para decodificar mp3")

    def synthesize(self, text, voice=None, speed=1.0):
        import asyncio

        import edge_tts

        rate = f"{int(round((speed - 1) * 100)):+d}%"
        with tempfile.TemporaryDirectory() as d:
            mp3, wav = os.path.join(d, "a.mp3"), os.path.join(d, "a.wav")
            asyncio.run(edge_tts.Communicate(text, voice or self.default_voice, rate=rate).save(mp3))
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", mp3, "-ac", "1", wav], check=True)
            a, sr = sf.read(wav, dtype="float32")
        return _to_mono_float(a), sr


BACKENDS = {
    "espeak": EspeakBackend,
    "kokoro": KokoroBackend,
    "xtts": XTTSBackend,
    "bark": BarkBackend,
    "edge": EdgeBackend,
}


def get_backend(name: str, **kwargs) -> TTSBackend:
    try:
        cls = BACKENDS[name]
    except KeyError:
        raise ValueError(f"backend desconhecido: {name}. Opções: {', '.join(BACKENDS)}") from None
    return cls(**kwargs)
