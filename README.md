# voicesim: fala humana realista em Python

O voicesim transforma um **roteiro com marcações** em áudio de uma pessoa falando. Ele junta três camadas:

1. **Voz (TTS)**: um motor neural de texto-para-fala, que você escolhe (Kokoro, XTTS, Bark, Edge ou espeak).
2. **Sons do corpo**: respiração, suspiro, risada, "hmm", estalo de boca, engolir, tosse e pigarro. São sintetizados por modelos de fonte e filtro (ruído turbulento, pulsos glotais com jitter e shimmer, formantes) e variam a cada uso, então nunca soam como o mesmo sample repetido. O tom da risada e do suspiro é estimado da própria voz gerada.
3. **Acústica**: microfone, sala (reverb), ruído de fundo (sala, escritório, rua, café, carro), compressão e simulação de telefone.

Além das marcações explícitas, o motor **respira sozinho** entre frases (a cada 2,5 a 6 s de fala), quebra frases longas nas vírgulas para "pegar ar", às vezes estala a boca antes de começar a falar e varia levemente o ritmo, o volume e as pausas.

## Instalação

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                 # núcleo (numpy, scipy, soundfile)
pip install -e ".[kokoro]"       # + um backend de voz (veja a tabela abaixo)
```

Também é preciso ter o `espeak-ng` (o Kokoro usa para fonemas em português) e o `ffmpeg` (para saída mp3 e para o backend edge):

```bash
sudo apt install espeak-ng ffmpeg      # Linux
```

```bash
brew install espeak-ng ffmpeg          # macOS
```

### Windows com placa Nvidia (XTTS)

Esta sequência foi testada com Python 3.11, PyTorch 2.11 (CUDA 12.6) e coqui-tts 0.29 numa RTX 3050 de 4 GB. Instale o PyTorch primeiro, com as duas versões iguais: torch e torchaudio desencontrados quebram o carregamento.

```bash
python -m venv .venv
```
```bash
.venv\Scripts\python -m pip install "torch==2.11.*" "torchaudio==2.11.*" --index-url https://download.pytorch.org/whl/cu126
```
```bash
.venv\Scripts\python -m pip install -e ".[xtts]"
```

Na primeira execução o XTTS baixa o modelo (~2 GB) e pede para aceitar a licença da Coqui (CPML, uso não comercial). Para aceitar sem a pergunta interativa, defina `COQUI_TOS_AGREED=1` antes de rodar.

| backend | realismo | offline | precisa de GPU | instalar | vozes pt-BR |
|---------|----------|---------|----------------|----------|-------------|
| `xtts`  | ★★★★★ | sim | recomendado | `pip install -e ".[xtts]"` | ~58 vozes prontas (`"Ana Florence"`...), clona de um `.wav` ou usa modelos prontos |
| `f5`    | ★★★★★ | sim | recomendado | `pip install -e ".[f5]"` | modelo pt-BR pronto; clona de um `.wav` de 5 a 12 s |
| `kokoro`| ★★★★☆ | sim | não | `pip install -e ".[kokoro]"` | `pf_dora`, `pm_alex`, `pm_santa` |
| `edge`  | ★★★★☆ | não (internet) | não | `pip install -e ".[edge]"` | `pt-BR-FranciscaNeural`, `pt-BR-AntonioNeural`, `pt-BR-ThalitaNeural`... |
| `bark`  | ★★★★☆ | sim | sim | `pip install -e ".[bark]"` | `v2/pt_speaker_0` a `9` (gera risadas e suspiros nativos) |
| `espeak`| ★☆☆☆☆ | sim | não | já vem com o espeak-ng | `pt-br` (robótico, serve só para testar) |

Para começar, use o **Kokoro**, que é leve e roda em CPU. Para o máximo de realismo, ou para imitar uma voz específica (com autorização da pessoa), use o **XTTS** com um `.wav` de referência.

## Vozes prontas (sem treinar nada)

**1. Vozes embutidas no XTTS.** O modelo XTTS v2 já vem com cerca de 58 vozes prontas. Todas falam português, porque o modelo é multilíngue. Na primeira vez ele baixa o modelo (~2 GB) e pede que você aceite a licença da Coqui (uso não comercial).

```bash
pip install -e ".[xtts]"
```
```bash
python -m voicesim -b xtts --listar-vozes
```
```bash
python -m voicesim exemplos/conversa.txt -b xtts -v "Ana Florence" -o saida/ana.wav
```

**2. Modelos prontos da comunidade.** Com `--modelo` você passa uma pasta local ou um repositório do Hugging Face (`usuario/repo` ou `usuario/repo/subpasta`), que é baixado uma vez e fica em cache.

- **XTTS:** qualquer pasta no formato do [xtts-webui](https://github.com/daswer123/xtts-webui) ou da Coqui (`model.pth`, `config.json`, `vocab.json`). Se a pasta tiver um `reference.wav`, ele vira a voz padrão.
  ```bash
  python -m voicesim roteiro.txt -b xtts --modelo pasta_do_modelo -o saida/a.wav
  ```
- **F5-TTS pt-BR** ([firstpixel/F5-TTS-pt-br](https://huggingface.co/firstpixel/F5-TTS-pt-br), licença CC-BY-NC, ~5 GB): um modelo treinado só em português. Ele é o padrão do backend `f5`. Precisa de um áudio de referência de 5 a 12 s, e copia dele a voz, o jeito de falar e até a respiração.
  ```bash
  pip install -e ".[f5]"
  ```
  ```bash
  python -m voicesim roteiro.txt -b f5 -v referencia.wav --ref-texto "o que é dito no áudio" -o saida/f5.wav
  ```
  Sem `--ref-texto`, ele transcreve o áudio sozinho com o Whisper.

**3. Clonagem instantânea.** Também não é treino: passe um `.wav` de 6 a 30 s de fala limpa em `-v`, no `xtts` ou no `f5`. Use a sua voz, uma voz com autorização ou gravações de bancos com licença livre, como o [Common Voice](https://commonvoice.mozilla.org/pt) (CC0).

**4. Kokoro e Edge** também têm vozes prontas (`--listar-vozes`). As do Kokoro rodam offline e as do Edge precisam de internet.

## Sons reais (respirações, suspiros, gemidos...)

Os sons sintetizados são aproximados. Para o máximo de realismo, use gravações reais. Se existir a pasta `amostras/sons/<tipo>/`, a marcação `[tipo]` sorteia uma das gravações dela no lugar do som sintetizado. Cada uso varia um pouco o volume e a duração, não repete a última amostra e, em sons com voz (gemido, risada, suspiro, hmm), ajusta o tom ao da voz que está falando.

- O nome da pasta pode ser uma marcação conhecida em português ou inglês (`respira`, `suspiro`, `risada`, `gemido`...) ou **um tipo novo**: com a pasta `amostras/sons/bocejo/`, `[bocejo]` passa a funcionar.
- As respirações automáticas entre frases também passam a usar `respira/`.

**Extrair de áudios que você já tem:**

```bash
python -m voicesim --extrair audio1.wav audio2.wav
```

As respirações encontradas (trechos audíveis sem voz entre as falas) vão direto para `amostras/sons/respira/`. Os sons vocais curtos e isolados (gemidos, "hmm", risadinhas, mas às vezes uma palavra solta) vão para `amostras/sons/_revisar/`: ouça e mova cada um para a pasta do tipo certo, e apague o que for palavra. Confira também `respira/` e apague o que não soar como respiração. Para ver o que está no banco:

```bash
python -m voicesim --listar-tons
```

As gravações ficam fora do git.

## Tons de voz (meloso, bravo, irônico...)

```
[tom: meloso] Ai, amor... que saudade de você.
[tom: bravo] Mas você nem me ligou ontem!
[tom: ironico] Claro, claro. Você estava muito ocupado.
[tom: normal] Enfim.
```

Cada tom age em duas camadas:

1. **Áudio de referência (o que mais muda o resultado).** No `xtts` e no `f5`, `[tom: bravo]` usa `amostras/tons/bravo.wav` como referência, e o modelo copia o jeito de falar dele. Grave **a mesma pessoa** em todos os tons, com 6 a 15 s cada; o guia completo está em [`amostras/tons/LEIAME.md`](amostras/tons/LEIAME.md). Para diálogos, use subpastas por voz: `amostras/tons/ana/bravo.wav`.
2. **Ajustes de ritmo (em qualquer backend).** Velocidade, pausas, frequência e volume das respirações, e volume da fala. Por exemplo, bravo fala mais rápido e com menos pausa, e meloso fala mais devagar e respira mais.

Tons com ajuste pronto: `meloso`, `carinhoso`, `sedutor`, `bravo`, `irritado`, `ironico`, `debochado`, `triste`, `cansado`, `animado`, `feliz`, `calmo`, `nervoso`, `assustado`, `sussurro`. Sinônimos comuns também funcionam (`raiva`, `sarcastico`, `doce`...). Qualquer outro nome funciona se existir o áudio de referência correspondente.

```bash
python -m voicesim --listar-tons
```
```bash
python -m voicesim exemplos/tons.txt -b xtts -v "Ana Florence" -o saida/tons.wav --verbose
```

Limitações: as vozes prontas do XTTS (como "Ana Florence") só têm o tom neutro, então sem referência o tom muda só no ritmo. E como a referência substitui a voz, o resultado soa como a pessoa da gravação, não como a voz pronta. A ironia depende muito do texto: "Sério? Ótimo. Que maravilha." funciona melhor que "Isso é ótimo."

## Uso

```bash
# arquivo de roteiro
python -m voicesim exemplos/conversa.txt -o saida/conversa.wav -b kokoro -v pf_dora

# texto direto, num café, com pouco reverb
python -m voicesim -t "Oi! [risada] Tudo bem? [respira] Então..." -b edge \
    --ambiente cafe --ambiente-db -30 --sala quarto -o saida/oi.mp3

# clonando uma voz com XTTS e simulando uma ligação
python -m voicesim exemplos/conversa.txt -b xtts -v minha_voz.wav --telefone -o saida/ligacao.wav

# diálogo com duas vozes
python -m voicesim exemplos/dialogo.txt -b kokoro -o saida/dialogo.wav

# ouvir cada som não-verbal isolado (não precisa de TTS)
python -m voicesim --demo-sons saida/sons --f0 200
```

Veja todas as opções com `python -m voicesim -h`. As principais:

| opção | efeito |
|-------|--------|
| `--sala` | `nenhuma`, `estudio`, `quarto`, `sala`, `escritorio`, `banheiro`, `salao` |
| `--ambiente`, `--ambiente-db` | ruído de fundo e o volume dele relativo à fala (−45 é discreto, −30 é bem presente) |
| `--respiracao-db` | volume das respirações (padrão −14 dB relativo à fala) |
| `--sem-respiracao-auto` | respira só onde o roteiro tiver a marcação |
| `--estalos 0..1` | frequência de estalos de boca |
| `--telefone` | banda de 300 a 3400 Hz, codec μ-law a 8 kHz |
| `--seed N` | resultado reproduzível |
| `--verbose` | mostra a linha do tempo (o que foi colocado e em que segundo) |

### Em Python

```python
from voicesim import render_script

render_script(
    "[estalo] Oi, tudo bem? [risada] Faz tempo! [suspiro] Bom, vamos lá.",
    "saida/teste.wav",
    backend="kokoro", voice="pf_dora", room="sala", ambience="escritorio", seed=7,
)
```

## Marcações do roteiro

Cada marcação tem nome em português ou em inglês. Acentos e maiúsculas são ignorados.

| marcação | som |
|----------|-----|
| `[respira]` / `[respira 1.4]` | inspiração (o número é a profundidade, de 0,4 a 1,6) |
| `[respira_curta]`, `[respira_fundo]`, `[expira]` | variações de respiração |
| `[suspiro]` | suspiro com voz soprada descendente |
| `[risada]` / `[risada 1.5]`, `[riso]` | risada (o número é a intensidade) e risinho pelo nariz |
| `[hmm]`, `[uhum]` | hesitação e concordância de boca fechada |
| `[estalo]`, `[engole]` | estalo de lábios e engolir saliva |
| `[tosse]`, `[pigarro]`, `[susto]` | tosse, limpar a garganta, inspiração de susto |
| `[gemido]` | gemido (bem melhor com gravações em `amostras/sons/gemido/`) |
| `[qualquer_nome]` | qualquer som com a pasta `amostras/sons/qualquer_nome/` |
| `[pausa 0.8]` | silêncio, em segundos |
| `[voz: nome]`, `[velocidade: 1.1]` | troca a voz ou a velocidade dali em diante |
| `[tom: bravo]`, `[tom: normal]` | troca o tom de voz (veja "Tons de voz") |
| linha em branco | novo parágrafo: pausa maior e respiração |
| `# texto` | comentário |

Pontuação também conta: `...` gera uma pausa longa, `?` e `!` pausas médias, `,` pausas curtas.

Com o backend **bark**, `[risada]`, `[suspiro]`, `[pigarro]` e `[susto]` são passados ao próprio modelo (`[laughs]`, `[sighs]`...), que os gera na voz do falante. Nos outros backends eles são sintetizados.

## Dicas para ficar mais natural

- Escreva como as pessoas falam: frases curtas, "tipo", "né", reticências, repetições ("eu, eu acho que...").
- Não exagere nas marcações. Uma risada ou um suspiro por parágrafo já basta, e as respirações automáticas cuidam do resto.
- Um ambiente discreto (`--ambiente sala --ambiente-db -45`) e um pouco de sala (`--sala quarto`) tiram o som de "seco demais" do TTS.
- Gere algumas vezes com `--seed` diferentes e escolha a melhor tomada.

## Estrutura

```
voicesim/
  script.py     leitura do roteiro e das marcações
  tts.py        backends de voz (kokoro, xtts, f5, bark, edge, espeak)
  nonverbal.py  respiração, suspiro, risada, tosse, estalos... (síntese procedural)
  dsp.py        ruídos, filtros, formantes, fonte glotal, estimativa de tom
  effects.py    microfone, reverb, ambientes, compressor, telefone
  engine.py     monta a linha do tempo e aplica a cadeia de efeitos
  cli.py        linha de comando
exemplos/       roteiros de exemplo
tests/          pytest (rodam sem modelo de TTS)
```

```bash
pip install -e ".[dev]" && pytest
```

## Uso responsável

Clonar a voz de alguém sem consentimento, ou usar áudio sintético para enganar pessoas (golpes, falsificações, desinformação), pode ser crime e viola os termos dos modelos. Use vozes próprias, vozes autorizadas ou as vozes padrão dos modelos.
