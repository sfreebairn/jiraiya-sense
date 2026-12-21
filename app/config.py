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
    images_dir: str = "data/images"
    data_dir: str = "data"
    db_path: str = "data/jiraiya_sense.db"


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def load_settings() -> Settings:
    """Build settings from the current environment, falling back to defaults."""
    port_raw = _env("JIRAIYA_PORT", str(Settings.port))
    try:
        port = int(port_raw)
    except ValueError as exc:
        raise ValueError(f"JIRAIYA_PORT must be an integer, got {port_raw!r}") from exc

    data_dir = _env("DATA_DIR", Settings.data_dir)
    image_backend_url = _env("IMAGE_BACKEND_URL", Settings.image_backend_url)
    return Settings(
        host=_env("JIRAIYA_HOST", Settings.host),
        port=port,
        ollama_base_url=_env("OLLAMA_BASE_URL", Settings.ollama_base_url),
        ollama_model=_env("OLLAMA_MODEL", Settings.ollama_model),
        image_backend_url=image_backend_url,
        comfyui_url=_env("COMFYUI_URL", image_backend_url),
        comfyui_checkpoint=_env("COMFYUI_CHECKPOINT", Settings.comfyui_checkpoint),
        images_dir=_env(
            "IMAGES_DIR", f"{data_dir.rstrip('/\\\\')}/images"
        ),
        data_dir=data_dir,
        db_path=_env("JIRAIYA_DB_PATH", Settings.db_path),
    )
