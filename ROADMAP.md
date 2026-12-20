# Roadmap

Jiraiya Sense is built in small iterations. Each milestone below matches a
GitHub Milestone, and work is tracked on the **Jiraiya Sense** project board
with the columns `Todo`, `In Progress`, `Test`, and `Done`.

Target machine: Windows (Command Prompt / PowerShell 5.1), NVIDIA GTX 1080 Ti
(11 GB VRAM, CUDA 12.6). Everything runs locally; phones connect over the LAN.

## Design decisions (locked in)

- **Stories** have a setup prompt, pinned **Story Memory / Scene Notes**, and a
  **visual style chosen at story creation**.
- **One-tap "Surprise me"** creates a new story with a generated setup.
- **Character reference profiles** store an appearance description and an
  optional reference image, so characters stay visually and narratively
  consistent.
- **Streaming replies** and **atomic Rollback** are the top chat controls.
  Rollback returns a story to any earlier message and deletes everything after
  it in one transaction.
- **ComfyUI** is the local image engine for Milestone 3, using IP-Adapter /
  reference-image workflows and the 11 GB VRAM handoff.
- **Storage** is local SQLite (Python stdlib `sqlite3`) with `stories`,
  `characters`, and `messages` tables.

## Baseline (done)

- [x] FastAPI server skeleton with `GET /api/health`
- [x] Environment-based settings (`app/config.py`)
- [x] Mobile-responsive dark HTML shell at `/`
- [x] Stdlib `unittest` regression suite in `tests/`

## Milestone 1: Core LAN Server & Local LLM Chat

- [ ] Local Ollama chat client adapter (`httpx`, list models, streaming chat)
- [ ] SQLite storage for stories, character references, and messages, with
      atomic rollback (`data/`, stdlib `sqlite3`)
- [ ] Mobile-first LAN chat UI (story list, chat view, streaming replies,
      Rollback control)
- [ ] Story creation with setup prompt, visual style, and one-tap
      "Surprise me"
- [ ] Listen on the LAN (`0.0.0.0`) so a phone browser can open the UI

## Milestone 2: Narrative Roleplay Engine

- [ ] Character reference profiles (name, appearance, notes, reference image)
      used in prompts for narrative consistency
- [ ] System prompts built from the story setup prompt and character profiles
- [ ] Editable, pinned Story Memory / Scene Notes injected into the prompt
- [ ] Regenerate, edit, and delete messages
- [ ] Sampling controls (temperature, top_p, repeat penalty, context size)

## Milestone 3: Local Image Generation & VRAM Handoff

- [ ] ComfyUI image backend adapter
- [ ] IP-Adapter / reference-image workflows using character reference images
      and the story's visual style
- [ ] VRAM handoff coordinator: unload the LLM before image generation on the
      11 GB GPU, then reload it for chat
- [ ] Scene-to-prompt builder that turns the current story context into an
      image prompt
- [ ] One-tap "Illustrate Scene" button in the chat UI

## Milestone 4: Mobile Polish & PWA

- [ ] Installable PWA manifest and icons (add to home screen)
- [ ] Per-story image gallery
- [ ] Story and character export & import
