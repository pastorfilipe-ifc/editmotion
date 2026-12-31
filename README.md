# EditMotion

**Landing page:** https://pastorfilipe-ifc.github.io/editmotion/

EditMotion é um editor open source, local e orientado por IA para transformar vídeos longos de fala, como sermões, aulas e palestras, em cortes verticais prontos para Reels, Shorts e TikTok. Ele transcreve palavra por palavra, corta pausas e hesitações, legenda em sincronia com a voz, anima as palavras de ênfase com motion design, reenquadra para 9:16 seguindo o rosto e passa o resultado por um portão de qualidade antes de entregar.

> **English summary.** EditMotion is an open-source, local-first, AI-assisted editor that turns long spoken videos (sermons, talks, lectures) into vertical short-form cuts. It transcribes word by word, removes pauses and hesitations, burns word-synced captions, animates emphasis words with motion design, reframes to 9:16 following the speaker's face, and runs a quality gate before delivery. Inference compute would fund LLM-assisted cut selection, titles, caption review and automation across open models such as DeepSeek, GLM and Kimi through an OpenAI/Anthropic-compatible API.

## O problema

Um sermão ou uma aula de 40 minutos guarda dezenas de cortes bons, mas editar cada um à mão leva horas: achar o trecho, cortar respiros, legendar palavra por palavra, animar, reenquadrar e conferir. Ferramentas automáticas genéricas costumam cortar no meio da frase, legendar fora de sincronia e entregar sem revisão. O EditMotion trata a fala como a linha do tempo principal: cada decisão de corte, legenda e animação nasce de um timestamp de palavra e pode ser revisada num plano legível antes do render.

## Como funciona

1. **Transcrição palavra por palavra** com faster-whisper local, em duas passadas: uma limpa para ortografia e uma literal para não perder hesitações e retomadas (`scripts/transcribe.py`).
2. **Plano de edição** que propõe cortes de pausa, hesitação e retomada, com dúvidas listadas para aprovação humana (`scripts/plan_edit.py`, `scripts/speech_edit.py`, `scripts/edl.py`). O plano sai em `edit-plan.md` e `edl.json` antes de qualquer render com `--plan-only`.
3. **Legendas sincronizadas** página a página, com destaque da palavra falada e regras de leitura e contraste (`scripts/build_captions.py`, `scripts/readable.py`).
4. **Motion design** sobre a palavra falada: títulos de abertura, palavras gigantes, cartelas com ícones, quadros que crescem na fala e cartão de fechamento (`scripts/motion.py`, `scripts/kinetic.py`, `scripts/cenas.py`, `scripts/palco.py`).
5. **Reenquadramento 9:16** seguindo o rosto, com caminho de câmera suave (`scripts/reframe.py`, `scripts/camera_path.py`).
6. **Render** com ffmpeg e libass, trilha instrumental baixa sob a voz e efeitos bem abaixo da fala (`scripts/render.py`, `scripts/trilha.py`).
7. **Portão de qualidade** que ouve e olha o resultado, mede contraste, sincronia e níveis, e reprova o que não passa (`scripts/quality_gate.py`).

## Recursos

- Corte de pausas, hesitações e retomadas com lista de dúvidas para aprovação.
- Legenda palavra por palavra com destaque, nunca fora da área segura da interface.
- Estilos prontos em `styles/` e perfis medidos a partir de um Reel de referência.
- Receitas visuais que variam paleta, forma e tipografia por tema da fala.
- Capa automática ao lado do MP4 e modo lote para pastas de vídeos.
- Tudo local: nenhum vídeo sai da máquina. Modelos de transcrição rodam em CPU.

## Arquitetura

```
vídeo longo
  -> transcribe.py      palavras com timestamps
  -> plan_edit.py       cortes propostos + dúvidas
  -> edl.py             plano legível (edit-plan.md, edl.json)
  -> build_captions.py  páginas de legenda sincronizadas
  -> motion.py          camada de motion design na palavra falada
  -> reframe.py         9:16 seguindo o rosto
  -> render.py          ffmpeg + libass
  -> quality_gate.py    ouve, olha, aprova ou reprova
```

Os módulos são Python puro com numpy, Pillow e OpenCV. O ponto de entrada é `scripts/edit_reel.py`.

## Uso de IA e inferência

Hoje a IA roda local: Whisper para transcrição, detecção de rosto e OCR opcional para medir referências. O próximo passo do projeto é uma camada de inferência LLM para as decisões editoriais que hoje são regras: selecionar os melhores cortes de um vídeo longo, propor títulos e ganchos, revisar legendas e nomes próprios, e classificar o tema da fala para escolher a receita visual. Essa camada foi desenhada para APIs compatíveis com OpenAI/Anthropic e modelos abertos como DeepSeek, GLM e Kimi, mantendo o vídeo e o áudio na máquina do usuário e enviando só texto de transcrição quando o usuário autorizar.

## Instalação

Requer Python 3.10+, ffmpeg com libass e as fontes dos estilos em `fonts/` (Montserrat, Poppins e outras fontes abertas; baixe do Google Fonts).

```bash
git clone https://github.com/pastorfilipe-ifc/editmotion.git
cd editmotion
python3 scripts/setup_env.py
python3 scripts/edit_reel.py meu-video.mp4 --plan-only
python3 scripts/edit_reel.py meu-video.mp4 --style impacto
```

Veja `examples/` para uma transcrição sintética e um plano de exemplo.

## Roadmap

- Seleção automática de cortes com LLM sobre a transcrição, com aprovação humana no plano.
- Títulos, ganchos e descrições gerados por modelo aberto via API compatível.
- Revisão de legendas e glossário de nomes com LLM.
- Interface web local para aprovar planos sem linha de comando.
- Pacote instalável e testes públicos de regressão visual.

## Estado do projeto

Este repositório publica o núcleo do EditMotion usado em produção para cortes verticais de fala. Fontes, modelos de visão e regras aprendidas de uso pessoal não acompanham o repo; os estilos e exemplos aqui são genéricos e sintéticos.

## Licença

MIT. Veja `LICENSE`.
