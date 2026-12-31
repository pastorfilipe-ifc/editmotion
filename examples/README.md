# Exemplos sintéticos

`words.example.json` é uma transcrição inventada, só para mostrar o formato que
`scripts/transcribe.py` produz e que o restante do pipeline consome: cada palavra
com `text`, `start`, `end` e `prob`. Nenhum dado real acompanha este repositório.

Para gerar o plano de um vídeo seu sem renderizar:

```bash
python3 scripts/edit_reel.py meu-video.mp4 --plan-only
```

O plano sai em `edit-plan.md` e `edl.json` ao lado da saída, para aprovação
antes do render.
