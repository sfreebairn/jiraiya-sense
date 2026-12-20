# Roadmap

Jiraiya Sense is built in small iterations. Each milestone below matches a
GitHub Milestone, and work is tracked on the **Jiraiya Sense** project board
with the columns `Todo`, `In Progress`, `Test`, and `Done`.

Target machine: Windows (Command Prompt / PowerShell 5.1), NVIDIA GTX 1080 Ti
(11 GB VRAM, CUDA 12.6). Everything runs locally; phones connect over the LAN.

## Baseline (done)

- [x] FastAPI server skeleton with `GET /api/health`
- [x] Environment-based settings (`app/config.py`)
- [x] Mobile-responsive dark HTML shell at `/`
- [x] Stdlib `unittest` regression suite in `tests/`

## Milestone 1: Core LAN Server & Local LLM Chat

- [ ] Local Ollama chat client adapter (`httpx`, list models, streaming chat)
- [ ] SQLite story and message persistence (`data/`, stdlib `sqlite3`)
- [ ] Mobile-first LAN chat UI (story list, chat view, send and stream replies)
- [ ] Listen on the LAN (`0.0.0.0`) so a phone browser can open the UI

## Milestone 2: Narrative Roleplay Engine

- [ ] Character cards and system prompts
- [ ] Editable story memory / lore notes injected into the prompt
- [ ] Regenerate, edit, and delete messages
- [ ] Sampling controls (temperature, top_p, repeat penalty, context size)

## Milestone 3: Local Image Generation & VRAM Handoff

- [ ] ComfyUI / Forge image backend adapter
- [ ] VRAM handoff coordinator: unload the LLM before image generation on the
      11 GB GPU, then reload it for chat
- [ ] Scene-to-prompt builder that turns the current story context into an
      image prompt
- [ ] One-tap "Illustrate Scene" button in the chat UI

## Milestone 4: Mobile Polish & PWA

- [ ] Installable PWA manifest and icons (add to home screen)
- [ ] Per-story image gallery
- [ ] Story and character export & import
