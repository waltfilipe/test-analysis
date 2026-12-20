"""Leitura de roteiros com marcações.

Exemplo:

    # comentário
    [voz: pf_dora]
    Oi! [risada] Tudo bem? [respira] Então... [pausa 0.8] eu queria te contar uma coisa.
    [suspiro] É complicado. [hmm] Deixa eu pensar.

Marcações aceitas (português ou inglês, sem diferenciar acentos/maiúsculas):

    [respira] [respira 1.3]   inspiração (argumento = profundidade 0.4..1.6)
    [respira_curta]           respiração rápida entre frases
    [respira_fundo]           inspiração + expiração longas
    [expira]                  expiração
    [suspiro]                 suspiro
    [risada] [risada 1.5]     risada (argumento = intensidade)
    [riso]                    risinho pelo nariz
    [hmm] [uhum]              hesitação / concordância de boca fechada
    [estalo]                  estalo de boca/lábios
    [engole]                  engolir saliva
    [tosse] [pigarro]         tosse / limpar a garganta
    [susto]                   inspiração de susto
    [gemido]                  gemido (melhor com gravações reais em amostras/sons/gemido/)
    [qualquer_nome]           qualquer som que tenha a pasta amostras/sons/qualquer_nome/
    [pausa 0.5]               silêncio (segundos)
    [voz: nome]               troca a voz (diálogos)
    [velocidade: 1.1]         velocidade da fala
    [tom: bravo]              troca o tom (usa amostras/tons/bravo.wav como referência no xtts/f5);
                              [tom: normal] volta ao tom neutro
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass
class Text:
    text: str


@dataclass
class Tag:
    name: str
    arg: str | None = None


ALIASES = {
    "breath": ["respira", "respiracao", "respirar", "inspira", "breath", "inhale"],
    "short_breath": ["respira_curta", "respiracao_curta", "short_breath"],
    "deep_breath": ["respira_fundo", "respiracao_funda", "deep_breath"],
    "exhale": ["expira", "expiracao", "exhale"],
    "sigh": ["suspiro", "suspira", "sigh", "sighs"],
    "laugh": ["risada", "rindo", "ri", "laugh", "laughs", "laughter"],
    "chuckle": ["riso", "risinho", "chuckle"],
    "hmm": ["hmm", "hum", "humm", "hm"],
    "uhum": ["uhum", "aham", "unhum"],
    "click": ["estalo", "click", "estalar", "boca"],
    "swallow": ["engole", "engolir", "swallow"],
    "cough": ["tosse", "tossir", "cough"],
    "throat": ["pigarro", "pigarrear", "clears_throat", "throat"],
    "gasp": ["susto", "gasp", "gasps", "ofego"],
    "moan": ["gemido", "geme", "gemer", "gemendo", "moan", "groan"],
    "pause": ["pausa", "pause", "silencio", "espera"],
    "voice": ["voz", "voice", "falante", "speaker"],
    "speed": ["velocidade", "speed", "ritmo"],
    "tone": ["tom", "tone", "emocao", "estilo", "humor"],
}
_LOOKUP = {alias: canon for canon, names in ALIASES.items() for alias in names}

_TAG_RE = re.compile(r"\[([^\[\]]+)\]")


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.strip().lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[\s\-]+", "_", s)


def parse_tag(body: str) -> Tag:
    body = body.strip()
    m = re.match(r"^([^:=\d]+?)\s*(?:[:=]\s*|\s+)(.+)$", body)
    name, arg = (m.group(1), m.group(2).strip()) if m else (body, None)
    key = _norm(name)
    if key not in _LOOKUP:
        # permite 'respira fundo' com espaço
        full = _norm(body)
        if full in _LOOKUP:
            return Tag(_LOOKUP[full])
        # marcação nova: vale se existir a pasta amostras/sons/<nome>/ (o motor confere)
        return Tag(key, arg)
    return Tag(_LOOKUP[key], arg)


def parse(script: str) -> list[Text | Tag]:
    tokens: list[Text | Tag] = []
    for line in script.splitlines():
        if line.lstrip().startswith("#"):
            continue
        if not line.strip():
            # linha em branco = mudança de parágrafo
            if tokens and not (isinstance(tokens[-1], Tag) and tokens[-1].name == "paragraph"):
                tokens.append(Tag("paragraph"))
            continue
        pos = 0
        for m in _TAG_RE.finditer(line):
            _add_text(tokens, line[pos : m.start()])
            tokens.append(parse_tag(m.group(1)))
            pos = m.end()
        _add_text(tokens, line[pos:] + " ")
    while tokens and isinstance(tokens[-1], Tag) and tokens[-1].name == "paragraph":
        tokens.pop()
    return tokens


def _add_text(tokens, s: str):
    if not s:
        return
    if tokens and isinstance(tokens[-1], Text):
        tokens[-1].text += s
    elif s.strip():
        tokens.append(Text(s))


_SENT_RE = re.compile(r"(.+?(?:\.\.\.|[.!?…]+|$))(?:\s+|$)", re.S)


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in _SENT_RE.findall(text) if s.strip()]
