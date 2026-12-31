# Compute plan

EditMotion today runs locally: Whisper transcription, face detection and
optional OCR on CPU, rendering with ffmpeg. The grant compute would fund the
editorial LLM layer that is currently rule based:

1. **Cut selection.** Rank candidate cuts in a long transcript by hook,
   completeness and quotability, then present them in the human-approved edit
   plan. Input is transcript text only, never the video.
2. **Titles and hooks.** Generate opening titles, closing phrases and
   descriptions from the approved cut transcript.
3. **Caption review.** Fix proper names, punctuation and glossary terms in
   word-level captions before burn-in.
4. **Theme classification.** Classify the talk theme to pick a visual recipe
   and emphasis lexicon.

Models: open models through an OpenAI/Anthropic-compatible API, starting with
DeepSeek and GLM class models for volume work and a larger Kimi class model
for cut ranking. Every LLM decision lands in `edit-plan.md` / `edl.json` for
human approval before rendering, and the quality gate stays local.

Privacy: video and audio never leave the user's machine. Only transcript text
is sent, only when the user enables the LLM layer.
