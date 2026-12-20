"""Linha de comando.

    python -m voicesim exemplos/conversa.txt -o saida/conversa.wav --backend kokoro
    python -m voicesim --texto "Oi! [risada] Tudo bem?" -o saida/oi.wav --backend edge
    python -m voicesim --demo-sons saida/sons      # gera cada som não-verbal isolado
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from . import effects, nonverbal, samples, tones
from .engine import SPEECH_RMS, Config, Renderer, save
from .tts import BACKENDS


def _demo_sounds(folder: str, sr: int, seed: int | None, f0: float, room: str):
    rng = np.random.default_rng(seed)
    for name, fn in nonverbal.SOUNDS.items():
        takes = [fn(sr, rng, f0, None) for _ in range(3)]
        gap = np.zeros(int(0.6 * sr))
        x = np.concatenate([np.concatenate([t, gap]) for t in takes]) * SPEECH_RMS
        x = effects.reverb(effects.mic(x, sr), sr, rng, room)
        x = x + effects.ambience(len(x), sr, rng, "sala") * SPEECH_RMS * 10 ** (-48 / 20)
        x = effects.normalize(x, -1.0, None) / max(1e-9, np.max(np.abs(x))) * 0.7
        path = os.path.join(folder, f"{name}.wav")
        save(x.astype(np.float32), path, sr)
        print("  ", path)


def main(argv=None):
    p = argparse.ArgumentParser(prog="voicesim", description="Gera fala humana realista a partir de um roteiro.")
    p.add_argument("roteiro", nargs="?", help="arquivo .txt com o roteiro (use '-' para stdin)")
    p.add_argument("--texto", "-t", help="roteiro direto na linha de comando")
    p.add_argument("-o", "--saida", default="saida/audio.wav", help="arquivo de saída (.wav/.flac/.ogg/.mp3)")
    p.add_argument("--backend", "-b", default="kokoro", choices=list(BACKENDS))
    p.add_argument("--voz", "-v", help="voz do backend (ou caminho de .wav para clonar no xtts)")
    p.add_argument("--modelo", "-m", help="modelo pronto (xtts/f5): pasta local ou repositório do Hugging Face "
                   "'usuario/repo[/subpasta]'")
    p.add_argument("--ref-texto", default="", help="f5: transcrição do áudio de referência (vazio = automático)")
    p.add_argument("--listar-vozes", action="store_true", help="lista as vozes prontas do backend e sai")
    p.add_argument("--tom", help="tom inicial (meloso, bravo, ironico, triste...); no roteiro use [tom: nome]")
    p.add_argument("--tons", default="amostras/tons", help="pasta com os áudios de referência de cada tom")
    p.add_argument("--listar-tons", action="store_true", help="lista os tons com preset e os com áudio na pasta")
    p.add_argument("--sons", default="amostras/sons", help="pasta do banco de sons reais (<tipo>/*.wav)")
    p.add_argument("--extrair", nargs="+", metavar="AUDIO",
                   help="recorta respirações e sons vocais desses áudios para a pasta --sons e sai")
    p.add_argument("--lang", help="idioma do backend (kokoro: p = pt-BR; xtts: pt)")
    p.add_argument("--velocidade", type=float, default=1.0)
    p.add_argument("--sr", type=int, default=24000, help="taxa de amostragem de saída")
    p.add_argument("--seed", type=int, help="semente para resultados reproduzíveis")
    p.add_argument("--sala", default="quarto", choices=list(effects.ROOMS))
    p.add_argument("--reverb", type=float, help="mistura do reverb 0..1 (padrão depende da sala)")
    p.add_argument("--ambiente", default="sala", choices=list(effects.AMBIENCES))
    p.add_argument("--ambiente-db", type=float, default=-45.0, help="volume do fundo relativo à fala")
    p.add_argument("--respiracao-db", type=float, default=-14.0, help="volume das respirações relativo à fala")
    p.add_argument("--sem-respiracao-auto", action="store_true", help="só respira onde o roteiro marcar")
    p.add_argument("--estalos", type=float, default=0.3, help="probabilidade de estalo de boca (0..1)")
    p.add_argument("--telefone", action="store_true", help="simula ligação telefônica")
    p.add_argument("--sem-humanizar", action="store_true", help="desliga variações aleatórias")
    p.add_argument("--demo-sons", metavar="PASTA", help="gera exemplos de cada som não-verbal e sai")
    p.add_argument("--f0", type=float, default=160.0, help="tom de voz (Hz) usado no --demo-sons")
    p.add_argument("--verbose", action="store_true", help="mostra a linha do tempo gerada")
    a = p.parse_args(argv)

    if a.demo_sons:
        print("Gerando sons não-verbais em", a.demo_sons)
        _demo_sounds(a.demo_sons, a.sr, a.seed, a.f0, a.sala)
        return

    bkw = {}
    if a.modelo:
        bkw["model"] = a.modelo
    if a.ref_texto:
        bkw["ref_text"] = a.ref_texto

    if a.extrair:
        total = {}
        for path in a.extrair:
            for kind, s, t, name in samples.extract(path, a.sons, sr=a.sr):
                total[kind] = total.get(kind, 0) + 1
                print(f"  {kind:9s} {s:6.2f}-{t:6.2f}s  {name}")
        print(f"Recortes: {total or 'nenhum'}.")
        print(f"Ouça {a.sons}/_revisar/ e mova cada arquivo para a pasta do tipo certo "
              f"(ex.: {a.sons}/gemido/, {a.sons}/risada/, {a.sons}/suspiro/). Apague o que for palavra.")
        print("Respirações já foram para respira/; apague as que não soarem como respiração.")
        return

    if a.listar_tons:
        print("Tons com ajuste de ritmo:", ", ".join(sorted(tones.PRESETS)))
        refs = tones.available(a.tons)
        print(f"Tons com áudio de referência em {a.tons}:", ", ".join(refs) if refs else "nenhum")
        bank = samples.SampleBank(a.sons, a.sr).types()
        print(f"Sons reais em {a.sons}:", ", ".join(f"{k} ({n})" for k, n in bank.items()) if bank else "nenhum")
        return

    if a.listar_vozes:
        from .tts import get_backend

        kw = dict(bkw, **({"lang": a.lang} if a.lang else {}))
        voices = get_backend(a.backend, **kw).list_voices()
        print("\n".join(voices) if voices else "este backend não tem vozes prontas: passe um .wav com -v")
        return

    if a.texto:
        script = a.texto
    elif a.roteiro == "-":
        script = sys.stdin.read()
    elif a.roteiro:
        with open(a.roteiro, encoding="utf-8") as f:
            script = f.read()
    else:
        p.error("informe um arquivo de roteiro ou --texto")

    cfg = Config(
        backend=a.backend, voice=a.voz, speed=a.velocidade, tone=a.tom, tones_dir=a.tons, sounds_dir=a.sons, lang=a.lang, sr=a.sr, seed=a.seed,
        auto_breaths=not a.sem_respiracao_auto, mouth_clicks=a.estalos, humanize=not a.sem_humanizar,
        breath_db=a.respiracao_db, room=a.sala, reverb_mix=a.reverb, ambience=a.ambiente,
        ambience_db=a.ambiente_db, phone=a.telefone, backend_kwargs=bkw,
    )
    r = Renderer(cfg)
    audio = r.render(script)
    save(audio, a.saida, cfg.sr)
    for w in dict.fromkeys(r.warnings):
        print("aviso:", w)
    if a.verbose:
        for t, label in r.log:
            if not label.startswith("pausa"):
                print(f"  {t:7.2f}s  {label}")
    print(f"OK: {a.saida} ({len(audio) / cfg.sr:.1f} s)")


def run():
    for stream in (sys.stdout, sys.stderr):  # console do Windows não usa UTF-8 por padrão
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass
    try:
        main()
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        sys.exit(f"erro: {e}")


if __name__ == "__main__":
    run()
