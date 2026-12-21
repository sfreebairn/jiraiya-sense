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

## Quick Setup (Windows)

From Command Prompt or PowerShell 5.1, run the setup script:

```bat
cd jiraiya-sense
.\setup.bat
```

It checks for Git, Python 3.10+, and Ollama and installs any that are missing
with `winget`. It then creates `.venv`, installs `requirements.txt`, and
reports your NVIDIA GPU. If Ollama has no models yet, it pulls the default
roleplay model (`hf.co/bartowski/MN-12B-Mag-Mell-R1-GGUF:Q4_K_M`). It then
installs ComfyUI v0.49.0 Windows portable (the `cu126` build, which supports
GTX 10-series cards) to `%USERPROFILE%\ComfyUI_windows_portable` and downloads
the default unfiltered SDXL checkpoint
(`lustifySDXLNSFWSFW_v20.safetensors`, about 6.9 GB) into its
`ComfyUI\models\checkpoints` folder. Large downloads use `curl.exe` with
resume, so if one is interrupted, run `setup.bat` again to continue. Finally
it runs the environment check and the test suite, and prints the start
command and the phone URL.

Setup options for ComfyUI:

```bat
cd jiraiya-sense
.\setup.bat -SkipComfyUI
.\setup.bat -ComfyUIPath "D:\AI\ComfyUI_windows_portable"
```

On GTX 10-series (Pascal) GPUs, do not run
`update_comfyui_and_python_dependencies.bat` inside the ComfyUI folder;
newer PyTorch builds drop GTX 10-series support.

To skip downloading the default model:

```bat
cd jiraiya-sense
.\setup.bat -SkipModelPull
```

To use a different default model:

```bat
cd jiraiya-sense
.\setup.bat -DefaultModel "llama3:8b"
```

To run only the environment check:

```bat
cd jiraiya-sense
.venv\Scripts\python -m app.setup_check
```

## Manual Setup (Windows)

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

Start ComfyUI (in its own window, if it is not already running) and the
server together:

```bat
cd jiraiya-sense
.\start.bat
```

Or start only the server:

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

## Roadmap

See [ROADMAP.md](ROADMAP.md).
