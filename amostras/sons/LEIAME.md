# Banco de sons reais

Uma pasta por tipo de som, com gravações dele: `respira/`, `suspiro/`, `risada/`, `gemido/`, `hmm/`...
A marcação `[tipo]` sorteia uma gravação da pasta. Pastas com nome novo viram marcações novas.

Para encher o banco a partir de áudios que você já tem:

    python -m voicesim --extrair audio1.wav audio2.wav

Depois ouça `_revisar/` e mova cada arquivo para a pasta certa (pastas que começam com `_` são ignoradas).

Dicas: 5 ou mais gravações por tipo (menos repetição), sem música de fundo, cada som recortado
com pouco silêncio antes e depois. Os arquivos de áudio não vão para o git.
