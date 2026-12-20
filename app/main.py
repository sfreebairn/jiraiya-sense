"""FastAPI application for Jiraiya Sense."""

from __future__ import annotations

from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app import __version__
from app.config import Settings, load_settings
from app.llm.ollama import (
    OllamaClient,
    OllamaConnectionError,
    OllamaError,
)

APP_NAME = "Jiraiya Sense"
STATIC_DIR = Path(__file__).parent / "static"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    model: str | None = None
    options: dict | None = None


def create_app(
    settings: Settings | None = None,
    ollama_client: OllamaClient | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title=APP_NAME, version=__version__)
    app.state.settings = settings or load_settings()
    app.state.ollama_client = ollama_client or OllamaClient(
        app.state.settings.ollama_base_url
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "app": APP_NAME, "version": __version__}

    @app.get("/api/models")
    def models() -> dict:
        try:
            model_names = app.state.ollama_client.list_models()
            return {
                "models": model_names,
                "default_model": app.state.settings.ollama_model,
            }
        except OllamaConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except OllamaError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/chat")
    def chat(request: ChatRequest) -> dict:
        request_model = request.model.strip() if request.model else ""
        settings_model = app.state.settings.ollama_model
        settings_model = settings_model.strip() if settings_model else ""
        used_model = request_model or settings_model

        if not used_model:
            raise HTTPException(
                status_code=400,
                detail="No model specified. Set 'model' in the request or OLLAMA_MODEL.",
            )

        messages = [
            {"role": message.role, "content": message.content}
            for message in request.messages
        ]

        try:
            reply = app.state.ollama_client.chat(
                model=used_model,
                messages=messages,
                options=request.options,
            )
            return {"model": used_model, "reply": reply}
        except OllamaConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except OllamaError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(html)

    return app


app = create_app()


def run() -> None:
    """Run the server using host/port from the environment."""
    settings = load_settings()
    uvicorn.run("app.main:app", host=settings.host, port=settings.port)


if __name__ == "__main__":
    run()
