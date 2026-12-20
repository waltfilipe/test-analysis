"""Backends de texto-para-fala. Todos devolvem (audio float32 mono, sample_rate).

Os imports pesados são feitos sob demanda, então só é preciso instalar o backend usado.

| backend | qualidade | offline | GPU | observações |
|---------|-----------|---------|-----|-------------|
| xtts    | ★★★★★     | sim     | recomendada | ~58 vozes prontas, clona de um .wav, aceita modelos prontos |
| f5      | ★★★★★     | sim     | recomendada | modelo pt-BR pronto; clona de um .wav de 5-12 s |
| bark    | ★★★★☆     | sim     | recomendada | gera risadas/suspiros nativos; mais lento e imprevisível |
| kokoro  | ★★★★☆     | sim     | não  | leve e rápido; vozes pt-BR: pf_dora, pm_alex, pm_santa |
| edge    | ★★★★☆     | não     | não  | vozes neurais da Microsoft (pt-BR-FranciscaNeural, pt-BR-AntonioNeural...) |
| espeak  | ★☆☆☆☆     | sim     | não  | robótico; útil para testar o pipeline |
"""
from __future__ import annotations

import io
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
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
    # True = aceita um áudio de referência em `voice` e copia o jeito de falar dele (usado pelos tons)
    supports_reference = False

    def synthesize(self, text: str, voice: str | None = None, speed: float = 1.0) -> tuple[np.ndarray, int]:
        raise NotImplementedError

    def list_voices(self) -> list[str]:
        return [self.default_voice] if self.default_voice else []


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

    def list_voices(self):
        return ["pf_dora", "pm_alex", "pm_santa"]


def _device(device: str | None) -> str:
    if device:
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def resolve_model(model: str, patterns: list[str] | None = None) -> str:
    """Aceita uma pasta local ou um repositório do Hugging Face ('usuario/repo' ou 'usuario/repo/subpasta').

    Repositórios são baixados uma única vez para o cache do Hugging Face (~/.cache/huggingface).
    """
    if os.path.exists(model):
        return model
    parts = model.strip("/").split("/")
    if len(parts) < 2:
        raise FileNotFoundError(f"modelo não encontrado: {model}")
    from huggingface_hub import snapshot_download  # pip install huggingface_hub

    repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
    allow = [f"{sub}/{p}" if sub else p for p in (patterns or ["*"])]
    root = snapshot_download(repo, allow_patterns=allow)
    return os.path.join(root, sub) if sub else root


class XTTSBackend(TTSBackend):
    """XTTS v2. Três jeitos de usar, nenhum precisa de treino:

    * vozes prontas embutidas no modelo:  voice="Ana Florence" (veja --listar-vozes)
    * clonagem instantânea de um áudio:   voice="pessoa.wav" (6-30 s de fala limpa)
    * modelo pronto de terceiros:         model="pasta/" ou model="usuario/repo[/subpasta]"
      (pasta no formato do xtts-webui / Coqui: model.pth, config.json, vocab.json,
       e opcionalmente speakers_xtts.pth e reference.wav)
    """

    name = "xtts"
    default_voice = "Ana Florence"
    supports_reference = True

    def __init__(self, lang: str = "pt", device: str | None = None, model: str | None = None,
                 temperature: float = 0.75, **_):
        self.lang, self.temperature = lang, temperature
        device = _device(device)
        self._latents: dict[str, tuple] = {}
        if model:
            from TTS.tts.configs.xtts_config import XttsConfig
            from TTS.tts.models.xtts import Xtts

            d = resolve_model(model, ["*.pth", "*.json", "*.wav"])
            cfg = XttsConfig()
            cfg.load_json(os.path.join(d, "config.json"))
            self.model = Xtts.init_from_config(cfg)
            self.model.load_checkpoint(cfg, checkpoint_dir=d, use_deepspeed=False)
            ref = os.path.join(d, "reference.wav")
            if os.path.isfile(ref):  # modelos do xtts-webui trazem a voz de referência
                self.default_voice = ref
        else:
            from TTS.api import TTS  # pip install coqui-tts

            self.model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").synthesizer.tts_model
        self.model.to(device)
        self.sr = self.model.config.audio.output_sample_rate

    def list_voices(self) -> list[str]:
        sm = getattr(self.model, "speaker_manager", None)
        return sorted(sm.speakers) if sm is not None and getattr(sm, "speakers", None) else []

    def _cond(self, voice: str):
        if voice not in self._latents:
            if os.path.isfile(voice):
                gpt, emb = self.model.get_conditioning_latents(audio_path=[voice])
            else:
                speakers = self.model.speaker_manager.speakers if self.model.speaker_manager else {}
                if voice not in speakers:
                    raise ValueError(f"voz '{voice}' não existe neste modelo. Use --listar-vozes "
                                     "ou passe um arquivo .wav para clonar.")
                gpt, emb = speakers[voice]["gpt_cond_latent"], speakers[voice]["speaker_embedding"]
            self._latents[voice] = (gpt, emb)
        return self._latents[voice]

    def synthesize(self, text, voice=None, speed=1.0):
        gpt, emb = self._cond(voice or self.default_voice)
        out = self.model.inference(text, self.lang, gpt, emb, temperature=self.temperature,
                                   speed=speed, enable_text_splitting=True)
        return _to_mono_float(out["wav"]), self.sr


class F5Backend(TTSBackend):
    """F5-TTS com o modelo pt-BR pronto da comunidade (firstpixel/F5-TTS-pt-br, licença CC-BY-NC).

    Clona a voz de um áudio curto de referência (5-12 s). Muito natural, inclusive em respirações
    e entonação, porque copia o estilo do áudio de referência.
    voice = caminho do .wav; ref_text = o que é dito nele (vazio = transcreve com Whisper).
    """

    name = "f5"
    default_voice = None
    supports_reference = True

    def __init__(self, model: str | None = None, ref_text: str = "", device: str | None = None, **_):
        from f5_tts.api import F5TTS  # pip install f5-tts

        model = model or "firstpixel/F5-TTS-pt-br/pt-br"
        path = model if os.path.isfile(model) else None
        if path is None:
            d = resolve_model(model, ["*.pt", "*.safetensors", "*.txt"])
            cands = sorted(f for f in os.listdir(d) if f.endswith((".pt", ".safetensors")))
            if not cands:
                raise FileNotFoundError(f"nenhum checkpoint .pt/.safetensors em {d}")
            path = os.path.join(d, "model_last.pt" if "model_last.pt" in cands else cands[-1])
        vocab = os.path.join(os.path.dirname(path), "vocab.txt")
        self.ref_text = ref_text
        self.f5 = F5TTS(model="F5TTS_Base", ckpt_file=path,
                        vocab_file=vocab if os.path.isfile(vocab) else "", device=_device(device))

    def synthesize(self, text, voice=None, speed=1.0):
        if not voice or not os.path.isfile(voice):
            raise ValueError("o backend f5 precisa de um áudio de referência: -v referencia.wav")
        ref_text = self.ref_text
        side = os.path.splitext(voice)[0] + ".txt"  # transcrição ao lado do áudio (ex.: tons/bravo.txt)
        if os.path.isfile(side):
            with open(side, encoding="utf-8") as f:
                ref_text = f.read().strip()
        wav, sr, _ = self.f5.infer(ref_file=voice, ref_text=ref_text, gen_text=text, speed=speed,
                                   remove_silence=False)
        return _to_mono_float(wav), sr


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

    def list_voices(self):
        import asyncio

        import edge_tts

        return sorted(v["ShortName"] for v in asyncio.run(edge_tts.list_voices()) if v["Locale"].startswith("pt"))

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
    "f5": F5Backend,
    "bark": BarkBackend,
    "edge": EdgeBackend,
}


def get_backend(name: str, **kwargs) -> TTSBackend:
    try:
        cls = BACKENDS[name]
    except KeyError:
        raise ValueError(f"backend desconhecido: {name}. Opções: {', '.join(BACKENDS)}") from None
    try:
        return cls(**kwargs)
    except ImportError as e:
        extra = {"espeak": None}.get(name, name)
        raise RuntimeError(f"o backend '{name}' não carregou: {e}\n"
                           f"Se faltar pacote, rode: pip install -e \".[{extra}]\"") from e
