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

    def run_image_job(self, ollama_client, model_to_unload: str | None, job_fn: Callable[[], T]) -> T:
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
            self._lock.release()