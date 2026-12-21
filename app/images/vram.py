"""Serialize image jobs that compete with Ollama for GPU memory."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


class VRAMBusyError(Exception):
    """An image job is already using the GPU."""


class VRAMManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    def run_image_job(
        self,
        ollama_client,
        model_to_unload: str | None,
        job_fn: Callable[[], T],
        comfyui_client=None,
    ) -> T:
        if not self._lock.acquire(blocking=False):
            raise VRAMBusyError("Another image generation job is already running")
        try:
            if model_to_unload and model_to_unload.strip():
                try:
                    ollama_client.unload_model(model_to_unload)
                except Exception:
                    logger.exception("Could not unload Ollama model %s before image generation", model_to_unload)
            return job_fn()
        finally:
            try:
                # ComfyUI keeps its checkpoint (~7 GB for SDXL) in VRAM after a
                # render. Release it so Ollama gets the full GPU on the next
                # chat, even when the render failed midway.
                release_comfyui_memory(comfyui_client)
            finally:
                self._lock.release()


def release_comfyui_memory(comfyui_client) -> None:
    """Best-effort ComfyUI VRAM release; never raises."""
    free_memory = getattr(comfyui_client, "free_memory", None)
    if not callable(free_memory):
        return
    try:
        free_memory()
    except Exception:
        logger.exception("Could not free ComfyUI memory")


def release_comfyui_memory_before_chat(app_state) -> None:
    """Free ComfyUI VRAM before an Ollama call, unless an image job is running."""
    manager = getattr(app_state, "vram_manager", None)
    if manager is not None and getattr(manager, "busy", False):
        return
    release_comfyui_memory(getattr(app_state, "comfyui_client", None))
