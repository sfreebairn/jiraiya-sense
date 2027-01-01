"""Runtime settings for Jiraiya Sense, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Server, local LLM, and image backend settings."""

    host: str = "0.0.0.0"
    port: int = 8000
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = ""
    image_backend_url: str = "http://127.0.0.1:8188"
    comfyui_url: str = "http://127.0.0.1:8188"
    comfyui_checkpoint: str = ""
    comfyui_engine: str = "sdxl"
    comfyui_flux_unet: str = ""
    comfyui_flux_clip_t5: str = "t5-v1_1-xxl-encoder-Q4_K_M.gguf"
    comfyui_flux_clip_l: str = "clip_l.safetensors"
    comfyui_flux_vae: str = "ae.safetensors"
    comfyui_flux_guidance: float = 3.5
    comfyui_flux_lora: str = ""
    comfyui_flux_lora_strength: float = 0.85
    comfyui_flux_steps: int = 18
    comfyui_timeout: float = 900.0
    images_dir: str = "data/images"
    data_dir: str = "data"
    db_path: str = "data/jiraiya_sense.db"
    comfyui_width: int = 768
    comfyui_height: int = 768
    comfyui_steps: int = 20
    comfyui_cfg: float = 7.0
    comfyui_sampler: str = "euler"
    comfyui_scheduler: str = "normal"


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name, str(default))
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _env_float(name: str, default: float) -> float:
    raw = _env(name, str(default))
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def load_settings() -> Settings:
    """Build settings from the current environment, falling back to defaults."""
    port_raw = _env("JIRAIYA_PORT", str(Settings.port))
    try:
        port = int(port_raw)
    except ValueError as exc:
        raise ValueError(f"JIRAIYA_PORT must be an integer, got {port_raw!r}") from exc

    data_dir = _env("DATA_DIR", Settings.data_dir)
    image_backend_url = _env("IMAGE_BACKEND_URL", Settings.image_backend_url)
    raw_engine = _env("COMFYUI_ENGINE", Settings.comfyui_engine).lower()
    comfyui_engine = raw_engine if raw_engine in {"sdxl", "flux"} else "sdxl"
    return Settings(
        host=_env("JIRAIYA_HOST", Settings.host),
        port=port,
        ollama_base_url=_env("OLLAMA_BASE_URL", Settings.ollama_base_url),
        ollama_model=_env("OLLAMA_MODEL", Settings.ollama_model),
        image_backend_url=image_backend_url,
        comfyui_url=_env("COMFYUI_URL", image_backend_url),
        comfyui_checkpoint=_env("COMFYUI_CHECKPOINT", Settings.comfyui_checkpoint),
        comfyui_engine=comfyui_engine,
        comfyui_flux_unet=_env("COMFYUI_FLUX_UNET", Settings.comfyui_flux_unet),
        comfyui_flux_clip_t5=_env("COMFYUI_FLUX_CLIP_T5", Settings.comfyui_flux_clip_t5),
        comfyui_flux_clip_l=_env("COMFYUI_FLUX_CLIP_L", Settings.comfyui_flux_clip_l),
        comfyui_flux_vae=_env("COMFYUI_FLUX_VAE", Settings.comfyui_flux_vae),
        comfyui_flux_guidance=_env_float(
            "COMFYUI_FLUX_GUIDANCE", Settings.comfyui_flux_guidance
        ),
        comfyui_flux_lora=_env("COMFYUI_FLUX_LORA", Settings.comfyui_flux_lora),
        comfyui_flux_lora_strength=_env_float(
            "COMFYUI_FLUX_LORA_STRENGTH", Settings.comfyui_flux_lora_strength
        ),
        comfyui_flux_steps=_env_int(
            "COMFYUI_FLUX_STEPS", Settings.comfyui_flux_steps
        ),
        comfyui_timeout=_env_float(
            "COMFYUI_TIMEOUT", Settings.comfyui_timeout
        ),
        images_dir=_env(
            "IMAGES_DIR", f"{data_dir.rstrip('/\\\\')}/images"
        ),
        data_dir=data_dir,
        db_path=_env("JIRAIYA_DB_PATH", Settings.db_path),
        comfyui_width=_env_int("COMFYUI_WIDTH", Settings.comfyui_width),
        comfyui_height=_env_int("COMFYUI_HEIGHT", Settings.comfyui_height),
        comfyui_steps=_env_int("COMFYUI_STEPS", Settings.comfyui_steps),
        comfyui_cfg=_env_float("COMFYUI_CFG", Settings.comfyui_cfg),
        comfyui_sampler=_env("COMFYUI_SAMPLER", Settings.comfyui_sampler),
        comfyui_scheduler=_env("COMFYUI_SCHEDULER", Settings.comfyui_scheduler),
    )
