# Spec 15 — Flux.1 Image Generation Engine

## Goal
Support **Flux.1 GGUF** image generation via ComfyUI (`ComfyUI-GGUF`) alongside the existing SDXL workflow so users on 11 GB VRAM GPUs (such as GTX 1080 Ti) can run Flux.1 for much stronger scene adherence, natural-language prompt understanding, and multi-character composition while keeping SDXL fully functional.

## Configuration (`app/config.py`)
Environment variables (all optional; SDXL remains the default for backwards compatibility):
- `COMFYUI_ENGINE`: `"sdxl"` (default) or `"flux"`.
- `COMFYUI_FLUX_UNET`: GGUF diffusion model filename in `ComfyUI/models/unet/` (default `""`, auto-picks first available GGUF from `UnetLoaderGGUF` when blank).
- `COMFYUI_FLUX_CLIP_T5`: T5-XXL encoder filename in `ComfyUI/models/clip/` (default `t5-v1_1-xxl-encoder-Q4_K_M.gguf`).
- `COMFYUI_FLUX_CLIP_L`: CLIP-L encoder filename in `ComfyUI/models/clip/` (default `clip_l.safetensors`).
- `COMFYUI_FLUX_VAE`: Flux VAE filename in `ComfyUI/models/vae/` (default `ae.safetensors`).
- `COMFYUI_FLUX_GUIDANCE`: `FluxGuidance` strength float (default `3.5`).
- `COMFYUI_FLUX_LORA`: Optional LoRA filename in `ComfyUI/models/loras/` applied via `LoraLoaderModelOnly` (default `""`, disabled).
- `COMFYUI_FLUX_LORA_STRENGTH`: Optional LoRA model strength float (default `0.85`).

## ComfyUI Flux Workflow (`app/images/comfyui.py`)
- `ComfyUIClient.list_flux_unets()` queries `/object_info/UnetLoaderGGUF` and returns installed `.gguf` unet names.
- `ComfyUIClient.flux_available()` checks `/object_info` for `UnetLoaderGGUF`, `DualCLIPLoaderGGUF`, and `FluxGuidance`.
- `ComfyUIClient.build_flux_workflow(...)` constructs a clean ComfyUI prompt graph:
  - `UnetLoaderGGUF` -> optional `LoraLoaderModelOnly` -> `KSampler` (`cfg=1.0`, `scheduler="simple"`, `sampler_name="euler"`).
  - `DualCLIPLoaderGGUF` (`type="flux"`) -> `CLIPTextEncode` -> `FluxGuidance` (positive) and `ConditioningZeroOut` (negative).
  - `EmptySD3LatentImage` -> `KSampler` -> `VAEDecode` (with `VAELoader`) -> `SaveImage`.
- `generate_image(..., engine="sdxl", ...)` dispatches to `build_flux_workflow` when `engine == "flux"` and keeps existing SDXL / IP-Adapter behavior unchanged when `engine == "sdxl"`.

## Flux Scene Prompts (`app/prompts.py`)
- `build_scene_image_prompt_messages(..., engine="sdxl")`:
  - When `engine == "flux"`, instructs Ollama to write natural-language English prose (2–4 vivid, concrete sentences, up to ~120 words) covering visual style, framing, exact character positions/interactions/expressions, clothing highlights, props, setting, and lighting — instead of SDXL comma-tag syntax.
- `finalize_scene_prompt(..., engine="sdxl")` allows up to 120 words when `engine == "flux"` (retaining the 60-word SDXL cap when `engine == "sdxl"`).

## Routes & Launcher (`app/routes/images.py`, `app/routes/portraits.py`, `scripts/start.ps1`)
- `GET /api/images/health` returns `"engine"`, `"flux_available"`, `"flux_unets"`, and `"selected_flux_unet"` alongside existing SDXL fields.
- Scene photo generation (`/api/stories/{id}/messages/{id}/image`) and portrait generation (`/api/stories/{id}/characters/{id}/portrait`, `/api/player-profile/portrait`) both honor `settings.comfyui_engine` (skipping SDXL-only IP-Adapter nodes cleanly when `engine == "flux"` with `ip_adapter_status = "unsupported_engine"` if portraits exist).
- `scripts/start.ps1` adds `-ImageEngine` (`sdxl` | `flux`) so users can launch Flux mode via `.\start.bat -ImageEngine flux`.
