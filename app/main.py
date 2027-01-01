"""FastAPI application for Jiraiya Sense."""

from __future__ import annotations

from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.config import Settings, load_settings
from app.images import ComfyUIClient, VRAMManager
from app.images.progress import ImageProgress
from app.llm.ollama import OllamaClient
from app.prompts import NARRATOR_RULE, VISUAL_STYLES, parse_json_object
from app.routes.characters import router as characters_router
from app.routes.chat import APP_NAME, router as chat_router
from app.routes.common import story_json as _story_json
from app.routes.images import router as images_router
from app.routes.image_lab import router as image_lab_router
from app.routes.portraits import router as portraits_router
from app.routes.stories import router as stories_router
from app.schemas import (
    AutoMemoryRequest,
    ChatMessage,
    ChatRequest,
    CreateCharacterRequest,
    CreateStoryRequest,
    GenerateImageRequest,
    InitialCharacter,
    PlayerProfileRequest,
    RollbackRequest,
    StoryMessageRequest,
    SurpriseStoryRequest,
    UpdateCharacterRequest,
    UpdateStoryRequest,
)
from app.storage import StoryStore

# Backwards-compatible alias for the old private helper name.
_parse_json_object = parse_json_object

STATIC_DIR = Path(__file__).parent / "static"

__all__ = [
    "APP_NAME",
    "STATIC_DIR",
    "NARRATOR_RULE",
    "VISUAL_STYLES",
    "AutoMemoryRequest",
    "ChatMessage",
    "ChatRequest",
    "CreateCharacterRequest",
    "CreateStoryRequest",
    "GenerateImageRequest",
    "InitialCharacter",
    "PlayerProfileRequest",
    "RollbackRequest",
    "StoryMessageRequest",
    "SurpriseStoryRequest",
    "UpdateCharacterRequest",
    "UpdateStoryRequest",
    "app",
    "create_app",
    "run",
]


def create_app(
    settings: Settings | None = None,
    ollama_client: OllamaClient | None = None,
    story_store: StoryStore | None = None,
    comfyui_client: ComfyUIClient | None = None,
    vram_manager: VRAMManager | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title=APP_NAME, version=__version__)
    app.state.settings = settings or load_settings()
    app.state.ollama_client = (
        ollama_client
        if ollama_client is not None
        else OllamaClient(app.state.settings.ollama_base_url)
    )
    app.state.story_store = (
        story_store
        if story_store is not None
        else StoryStore(app.state.settings.db_path)
    )
    app.state.comfyui_client = (
        comfyui_client
        if comfyui_client is not None
        else ComfyUIClient(
            app.state.settings.comfyui_url,
            generation_timeout=app.state.settings.comfyui_timeout,
        )
    )
    app.state.vram_manager = vram_manager if vram_manager is not None else VRAMManager()
    app.state.image_progress = ImageProgress()
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.middleware("http")
    async def revalidate_static_files(request, call_next):
        # Ask browsers (especially phones) to revalidate app.js/styles.css and
        # the index page on every load, so a git pull + restart is picked up
        # instead of a stale cached copy.
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path == "/static" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.include_router(chat_router)
    app.include_router(stories_router)
    app.include_router(characters_router)
    app.include_router(images_router)
    app.include_router(image_lab_router)
    app.include_router(portraits_router)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(html, headers={"Cache-Control": "no-cache"})

    return app


app = create_app()


def run() -> None:
    """Run the server using host/port from the environment."""
    settings = load_settings()
    uvicorn.run("app.main:app", host=settings.host, port=settings.port)


if __name__ == "__main__":
    run()
