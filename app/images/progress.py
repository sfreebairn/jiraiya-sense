"""Thread-safe progress state for a single image-generation job."""

from __future__ import annotations

import threading
import uuid


_IDLE = {
    "active": False,
    "story_id": None,
    "message_id": None,
    "stage": "idle",
    "step": 0,
    "total_steps": 0,
    "percent": 0,
}
_STAGE_PERCENT = {
    "prompting": 8,
    "unloading": 15,
    "saving": 98,
}


class ImageProgress:
    """Track one image job and reject updates from stale owners."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._token: str | None = None
        self._snapshot = dict(_IDLE)

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._snapshot)

    def begin(self, story_id: int, message_id: int) -> str | None:
        with self._lock:
            if self._token is not None:
                return None
            token = uuid.uuid4().hex
            self._token = token
            self._snapshot = {
                "active": True,
                "story_id": story_id,
                "message_id": message_id,
                "stage": "prompting",
                "step": 0,
                "total_steps": 0,
                "percent": _STAGE_PERCENT["prompting"],
            }
            return token

    def set_stage(self, token: str | None, stage: str, total_steps: int | None = None) -> None:
        with self._lock:
            if token is None or token != self._token:
                return
            self._snapshot["stage"] = stage
            if stage == "rendering":
                self._snapshot["step"] = 0
                if total_steps is not None:
                    self._snapshot["total_steps"] = max(0, int(total_steps))
                self._snapshot["percent"] = 15
            else:
                self._snapshot["percent"] = _STAGE_PERCENT.get(stage, 0)

    def set_render_step(self, token: str | None, step: int, total_steps: int) -> None:
        with self._lock:
            if token is None or token != self._token:
                return
            if total_steps <= 0:
                return
            bounded_step = min(max(int(step), 0), int(total_steps))
            self._snapshot.update(
                stage="rendering",
                step=bounded_step,
                total_steps=int(total_steps),
                percent=15 + round(80 * bounded_step / int(total_steps)),
            )

    def finish(self, token: str | None) -> None:
        with self._lock:
            if token is None or token != self._token:
                return
            self._token = None
            self._snapshot = dict(_IDLE)
