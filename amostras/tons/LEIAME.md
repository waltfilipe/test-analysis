# Áudios de referência dos tons

Coloque aqui um áudio por tom, com o nome do tom: `meloso.wav`, `bravo.wav`, `ironico.wav`, `triste.wav`...
No roteiro, `[tom: bravo]` faz o xtts/f5 copiar o jeito de falar de `bravo.wav`.

Para diálogos, crie uma subpasta por voz (o nome passado em `[voz: ...]` ou `-v`, ou o nome do .wav da voz):
`amostras/tons/ana/bravo.wav`, `amostras/tons/joao/bravo.wav`. A subpasta tem prioridade sobre a pasta geral.

## Como gravar

- **A mesma pessoa em todos os tons.** O modelo copia a voz junto com o tom; pessoas diferentes = voz mudando.
- **6 a 15 segundos** de fala contínua por tom (f5: 5 a 12 s), frases naturais, sem música nem eco.
- **Exagere um pouco o tom**: o modelo suaviza o que copia.
- Fale um texto que combine com o tom (bravo: reclamação; meloso: carinho; irônico: "Claro, ótimo, maravilha...").
- Mesmo microfone e mesmo lugar em todas as gravações.
- Para o f5, salve a transcrição ao lado: `bravo.txt` com o que foi dito em `bravo.wav`.

Os áudios ficam fora do git (o `.gitignore` ignora `*.wav`), então a sua voz não vai para o GitHub.
