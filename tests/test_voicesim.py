import shutil

import numpy as np
import pytest

from voicesim import Config, Renderer, parse
from voicesim import effects, nonverbal
from voicesim.script import Tag, Text, split_sentences
from voicesim.tts import TTSBackend

SR = 24000


class ToneBackend(TTSBackend):
    """Backend falso: um tom com 'sílabas', para testar sem modelo de TTS."""
    name = "tone"

    def synthesize(self, text, voice=None, speed=1.0):
        n = int(0.06 * SR * max(1, len(text.split())) / speed)
        t = np.arange(n) / SR
        return (0.3 * np.sin(2 * np.pi * 180 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t))).astype(np.float32), SR


def test_parse_tags_pt_en_and_accents():
    toks = parse("Oi [risada] tudo [Respiração] bem? [pausa 0.5] [voz: pf_dora] [laughs]\n\nFim.")
    names = [t.name for t in toks if isinstance(t, Tag)]
    assert names == ["laugh", "breath", "pause", "voice", "laugh", "paragraph"]
    assert [t.arg for t in toks if isinstance(t, Tag) and t.name in ("pause", "voice")] == ["0.5", "pf_dora"]
    assert isinstance(toks[0], Text) and toks[0].text.strip() == "Oi"


def test_unknown_tag_needs_sound_folder(tmp_path):
    assert parse("[bocejo]")[0].name == "bocejo"
    r = Renderer(Config(seed=0, sounds_dir=str(tmp_path)), backend=ToneBackend())
    with pytest.raises(ValueError, match="bocejo"):
        r.render("Oi [bocejo]")


def test_split_sentences():
    assert split_sentences("Oi. Tudo bem? Então... ok!") == ["Oi.", "Tudo bem?", "Então...", "ok!"]


@pytest.mark.parametrize("name", list(nonverbal.SOUNDS))
def test_nonverbal_sounds_are_sane(name):
    rng = np.random.default_rng(0)
    x = nonverbal.SOUNDS[name](SR, rng, 160.0, None)
    assert x.ndim == 1 and len(x) > SR * 0.01
    assert np.isfinite(x).all()
    assert 0 < np.sqrt(np.mean(x**2)) < 5


@pytest.mark.parametrize("kind", effects.AMBIENCES)
def test_ambiences(kind):
    x = effects.ambience(SR, SR, np.random.default_rng(0), kind)
    assert np.isfinite(x).all() and len(x) == SR


def test_render_with_fake_backend_is_deterministic():
    script = "Oi, tudo bem? [risada] Faz tempo.\n\n[suspiro] Então... [pausa 0.3] é isso."
    cfg = dict(seed=42, room="sala", ambience="cafe", phone=True)
    a = Renderer(Config(**cfg), backend=ToneBackend()).render(script)
    b = Renderer(Config(**cfg), backend=ToneBackend()).render(script)
    assert np.array_equal(a, b)
    assert np.isfinite(a).all() and np.max(np.abs(a)) <= 1.0
    assert len(a) / SR > 3


def test_auto_breaths_inserted():
    r = Renderer(Config(seed=1, breath_every=(0.1, 0.2)), backend=ToneBackend())
    r.render("Primeira frase aqui. Segunda frase aqui. Terceira frase aqui.")
    assert sum("respira (auto)" in label for _, label in r.log) >= 2


def test_native_tags_go_to_text():
    class Native(ToneBackend):
        native_tags = {"laugh": "[laughs]"}
        seen = []

        def synthesize(self, text, voice=None, speed=1.0):
            self.seen.append(text)
            return super().synthesize(text, voice, speed)

    b = Native()
    r = Renderer(Config(seed=0, auto_breaths=False), backend=b)
    r.render("Oi [risada] tudo bem")
    assert any("[laughs]" in s for s in b.seen)
    assert not any(label == "laugh" for _, label in r.log)


@pytest.mark.skipif(not shutil.which("espeak-ng"), reason="espeak-ng não instalado")
def test_render_espeak():
    a = Renderer(Config(backend="espeak", seed=0)).render("Olá. [respira] Teste.")
    assert len(a) > SR


def test_resolve_model_local_folder(tmp_path):
    from voicesim.tts import resolve_model

    assert resolve_model(str(tmp_path)) == str(tmp_path)
    with pytest.raises(FileNotFoundError):
        resolve_model("nao_existe")


def test_tones_reference_and_presets(tmp_path):
    import soundfile as sf

    from voicesim import tones

    (tmp_path / "Ana").mkdir()
    sf.write(tmp_path / "bravo.wav", np.zeros(SR // 10), SR)
    sf.write(tmp_path / "Ana" / "meloso.wav", np.zeros(SR // 10), SR)

    class Cloner(ToneBackend):
        supports_reference = True

        def __init__(self):
            self.calls = []

        def synthesize(self, text, voice=None, speed=1.0):
            self.calls.append((text.strip(), voice, speed))
            return super().synthesize(text, voice, speed)

    b = Cloner()
    r = Renderer(Config(seed=0, auto_breaths=False, humanize=False, tones_dir=str(tmp_path), voice="Ana"),
                 backend=b)
    r.render("Neutro. [tom: Bravo] Grito. [tom: meloso] Doce. [tom: irônico] Claro. [tom: normal] Fim.")
    by_text = {t: (v, s) for t, v, s in b.calls}
    assert by_text["Neutro."] == ("Ana", 1.0)
    assert by_text["Grito."][0].endswith("bravo.wav") and by_text["Grito."][1] > 1.0
    assert by_text["Doce."][0].endswith("meloso.wav") and by_text["Doce."][1] < 1.0   # pasta do falante
    assert by_text["Claro."][0] == "Ana" and by_text["Claro."][1] < 1.0               # só preset
    assert by_text["Fim."] == ("Ana", 1.0)
    assert any("ironico" in w or "irônico" in w for w in r.warnings)
    assert tones.normalize("Sarcástico") == "ironico"
    assert set(tones.available(str(tmp_path))) == {"bravo", "Ana/meloso"}


def test_sample_bank_replaces_synthesis_and_accepts_new_types(tmp_path):
    import soundfile as sf

    for folder in ("respira", "gemido", "bocejo"):
        (tmp_path / folder).mkdir()
        for i in range(2):
            t = np.arange(int(0.4 * SR)) / SR
            sf.write(tmp_path / folder / f"{i}.wav", 0.2 * np.sin(2 * np.pi * (200 + 50 * i) * t), SR)
    (tmp_path / "_revisar").mkdir()
    sf.write(tmp_path / "_revisar" / "x.wav", np.zeros(100), SR)

    r = Renderer(Config(seed=0, sounds_dir=str(tmp_path), auto_breaths=False), backend=ToneBackend())
    assert r.bank.types() == {"breath": 2, "moan": 2, "bocejo": 2}   # _revisar é ignorada
    a = r.render("Oi. [respira] Tudo bem? [gemido] [bocejo] [bocejo] Fim.")
    assert np.isfinite(a).all()
    labels = [l for _, l in r.log]
    assert labels.count("bocejo") == 2 and "moan" in labels


def test_extract_finds_breath_between_speech(tmp_path):
    import soundfile as sf

    from voicesim.samples import extract

    rng = np.random.default_rng(0)
    t = np.arange(int(0.8 * SR)) / SR
    speech = 0.3 * np.sign(np.sin(2 * np.pi * 150 * t)) * np.hanning(len(t))   # "fala" vozeada
    from voicesim import dsp

    breath = 0.03 * dsp.set_rms(dsp.bandpass(rng.standard_normal(int(0.5 * SR)), 500, 3500, SR), 1)
    breath *= np.hanning(len(breath))
    sil = np.zeros(int(0.3 * SR))
    x = np.concatenate([speech, sil, breath, sil, speech])
    sf.write(tmp_path / "in.wav", x, SR)
    found = extract(str(tmp_path / "in.wav"), str(tmp_path / "out"))
    breaths = [(s, e) for k, s, e, _ in found if k == "respira"]
    assert len(breaths) == 1 and 1.0 < breaths[0][0] < 1.2 and 1.5 < breaths[0][1] < 1.75
