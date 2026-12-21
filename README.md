# Jiraiya Sense

A 100% local narrative roleplay chat and scene illustration server. It runs on
your Windows PC and you use it from a phone browser on the same local network.

- **Chat:** a local LLM served by [Ollama](https://ollama.com/)
- **Images:** a local ComfyUI (or Forge) backend
- **Server:** Python + FastAPI, with a mobile-first web UI
- **Storage:** local SQLite in `data/` (never committed)

## Architecture

```
Phone browser ──LAN/Wi-Fi──> Jiraiya Sense (FastAPI, port 8000)
                                 ├──> Ollama        http://127.0.0.1:11434  (chat)
                                 └──> ComfyUI       http://127.0.0.1:8188  (images)
```

**11 GB VRAM (GTX 1080 Ti):** the chat model and the image model do not both
fit in VRAM comfortably. Planned for Milestone 3, the server will unload the
LLM from Ollama before generating an image, then load it back for chat.

**LAN phone access:** the server listens on `0.0.0.0:8000` by default. From
your phone, open `http://<PC-LAN-IP>:8000`. You may need to allow Python
through Windows Firewall on private networks.

## Requirements

- Windows 10/11
- Python 3.10 or newer
- Ollama (for chat, starting in Milestone 1)
- ComfyUI or Forge (for images, starting in Milestone 3)

## Setup (Windows)

Clone the repository:

```bat
git clone https://github.com/sfreebairn/jiraiya-sense.git
```

Create and activate a virtual environment, then install dependencies.

Command Prompt:

```bat
cd jiraiya-sense
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

PowerShell 5.1:

```powershell
cd jiraiya-sense
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks `Activate.ps1`, run this once and try again:

```powershell
cd jiraiya-sense
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

## Run

```bat
cd jiraiya-sense
.venv\Scripts\python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open <http://127.0.0.1:8000> on the PC, or
`http://<PC-LAN-IP>:8000` on your phone. Find the PC's LAN IP with:

```bat
cd jiraiya-sense
ipconfig
```

## Test

```bat
cd jiraiya-sense
.venv\Scripts\python -m unittest discover -s tests -v
```

## Configuration

All settings are optional environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `JIRAIYA_HOST` | `0.0.0.0` | Address the server binds to |
| `JIRAIYA_PORT` | `8000` | Port the server listens on |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama server |
| `OLLAMA_MODEL` | *(empty)* | Ollama model name for chat |
| `IMAGE_BACKEND_URL` | `http://127.0.0.1:8188` | Local ComfyUI / Forge server |
| `DATA_DIR` | `data` | Local stories and generated images |

## Story Bible

Generate a Story Bible from a premise with `POST /api/story-bible/generate`.
The request accepts `premise`, optional `model`, `structure_mode`
(`three_act` by default or `kishotenketsu`), and optional `characters` and
`memories`. The response is a serializable Story Bible containing act goals,
the current act, world rules, characters, and memories. Store it with the
story. To switch a saved Story Bible and reset to that structure's default
acts, use `StoryBible.from_dict(data).set_structure_mode("kishotenketsu")`,
then serialize it with `.to_dict()`.

Pass the saved object as `story_bible` in `POST /api/chat` to include its
current act goal, player-agency guidance, hooks, world rules, characters, and
memories in the model context. Hard world rules are treated as constraints
that take precedence over improvisation.

## Roadmap

See [ROADMAP.md](ROADMAP.md).
