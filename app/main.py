"""FastAPI application for Jiraiya Sense."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import __version__
from app.config import Settings, load_settings
from app.llm.ollama import (
    OllamaClient,
    OllamaConnectionError,
    OllamaError,
)
from app.storage import (
    CharacterNotFoundError,
    MessageNotFoundError,
    StoryNotFoundError,
    StoryStore,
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


class CreateStoryRequest(BaseModel):
    title: str
    setup_prompt: str | None = None
    story_memory: str | None = None
    visual_style: str | None = None
    model: str | None = None


class UpdateStoryRequest(BaseModel):
    title: str | None = None
    setup_prompt: str | None = None
    story_memory: str | None = None
    visual_style: str | None = None
    model: str | None = None


class StoryMessageRequest(BaseModel):
    content: str
    model: str | None = None
    options: dict | None = None


class RollbackRequest(BaseModel):
    message_id: int


class CreateCharacterRequest(BaseModel):
    name: str
    appearance: str | None = None
    notes: str | None = None
    reference_image_path: str | None = None


class UpdateCharacterRequest(BaseModel):
    name: str | None = None
    appearance: str | None = None
    notes: str | None = None
    reference_image_path: str | None = None


def _story_json(story) -> dict:
    data = asdict(story)
    data["visual_style"] = data.pop("style")
    return data


def create_app(
    settings: Settings | None = None,
    ollama_client: OllamaClient | None = None,
    story_store: StoryStore | None = None,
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
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def build_story_messages(story, content: str) -> list[dict[str, str]]:
        store = app.state.story_store
        sections: list[str] = []
        if story.setup_prompt.strip():
            sections.append(story.setup_prompt.strip())
        if story.story_memory.strip():
            sections.append("Story memory:\n" + story.story_memory.strip())

        characters = store.list_characters(story.id)
        if characters:
            character_lines = []
            for character in characters:
                line = "- " + character.name
                if character.appearance.strip():
                    line += ": " + character.appearance.strip()
                if character.notes.strip():
                    line += " (" + character.notes.strip() + ")"
                character_lines.append(line)
            sections.append("Characters:\n" + "\n".join(character_lines))
        if story.style.strip():
            sections.append("Visual style: " + story.style.strip())

        ollama_messages: list[dict[str, str]] = []
        if sections:
            ollama_messages.append(
                {"role": "system", "content": "\n\n".join(sections)}
            )
        ollama_messages.extend(
            {"role": message.role, "content": message.content}
            for message in store.list_messages(story.id)
        )
        ollama_messages.append({"role": "user", "content": content})
        return ollama_messages

    def require_character_in_story(story_id: int, character_id: int):
        store = app.state.story_store
        try:
            characters = store.list_characters(story_id)
        except StoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        for character in characters:
            if character.id == character_id:
                return character
        raise HTTPException(
            status_code=404,
            detail=f"Character {character_id} not found in story {story_id}",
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

    @app.get("/api/stories")
    def list_stories() -> dict:
        return {
            "stories": [
                _story_json(story) for story in app.state.story_store.list_stories()
            ]
        }

    @app.post("/api/stories", status_code=201)
    def create_story(request: CreateStoryRequest) -> dict:
        if not request.title.strip():
            raise HTTPException(status_code=400, detail="title must not be blank")
        story = app.state.story_store.create_story(
            request.title,
            setup_prompt=request.setup_prompt or "",
            story_memory=request.story_memory or "",
            style=request.visual_style or "photorealistic",
            model=request.model or "",
        )
        return {"story": _story_json(story)}

    @app.get("/api/stories/{story_id}")
    def get_story(story_id: int) -> dict:
        try:
            store = app.state.story_store
            story = store.get_story(story_id)
            characters = store.list_characters(story_id)
            messages = store.list_messages(story_id)
        except StoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "story": _story_json(story),
            "characters": [asdict(character) for character in characters],
            "messages": [asdict(message) for message in messages],
        }

    @app.get("/api/stories/{story_id}/characters")
    def list_characters(story_id: int) -> dict:
        try:
            characters = app.state.story_store.list_characters(story_id)
        except StoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"characters": [asdict(character) for character in characters]}

    @app.post("/api/stories/{story_id}/characters", status_code=201)
    def create_character(story_id: int, request: CreateCharacterRequest) -> dict:
        if not request.name.strip():
            raise HTTPException(status_code=400, detail="name must not be blank")
        try:
            character = app.state.story_store.add_character(
                story_id,
                request.name,
                appearance=request.appearance or "",
                notes=request.notes or "",
                reference_image_path=request.reference_image_path,
            )
        except StoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"character": asdict(character)}

    @app.patch("/api/stories/{story_id}/characters/{character_id}")
    def update_character(
        story_id: int,
        character_id: int,
        request: UpdateCharacterRequest,
    ) -> dict:
        require_character_in_story(story_id, character_id)

        if "name" in request.model_fields_set and request.name is not None:
            if not request.name.strip():
                raise HTTPException(status_code=400, detail="name must not be blank")

        updates = {}
        if "name" in request.model_fields_set and request.name is not None:
            updates["name"] = request.name
        if "appearance" in request.model_fields_set and request.appearance is not None:
            updates["appearance"] = request.appearance
        if "notes" in request.model_fields_set and request.notes is not None:
            updates["notes"] = request.notes
        if "reference_image_path" in request.model_fields_set:
            updates["reference_image_path"] = request.reference_image_path

        try:
            character = app.state.story_store.update_character(
                character_id,
                **updates,
            )
        except CharacterNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"character": asdict(character)}

    @app.delete("/api/stories/{story_id}/characters/{character_id}")
    def delete_character(story_id: int, character_id: int) -> dict:
        require_character_in_story(story_id, character_id)
        try:
            app.state.story_store.delete_character(character_id)
        except CharacterNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"deleted": True, "character_id": character_id}

    @app.patch("/api/stories/{story_id}")
    def update_story(story_id: int, request: UpdateStoryRequest) -> dict:
        store = app.state.story_store
        try:
            store.get_story(story_id)
        except StoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        updates = {
            key: value
            for key, value in request.model_dump(exclude_unset=True).items()
            if value is not None
        }
        if "visual_style" in updates:
            updates["style"] = updates.pop("visual_style")
        try:
            story = store.update_story(story_id, **updates)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except StoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"story": _story_json(story)}

    @app.delete("/api/stories/{story_id}")
    def delete_story(story_id: int) -> dict:
        try:
            app.state.story_store.delete_story(story_id)
        except StoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"deleted": True, "story_id": story_id}

    @app.post("/api/stories/{story_id}/messages", status_code=201)
    def send_story_message(story_id: int, request: StoryMessageRequest) -> dict:
        store = app.state.story_store
        try:
            story = store.get_story(story_id)
        except StoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if not request.content.strip():
            raise HTTPException(status_code=400, detail="content must not be blank")

        request_model = request.model.strip() if request.model else ""
        story_model = story.model.strip() if story.model else ""
        settings_model = app.state.settings.ollama_model
        settings_model = settings_model.strip() if settings_model else ""
        used_model = request_model or story_model or settings_model
        if not used_model:
            raise HTTPException(
                status_code=400,
                detail="No model specified. Set a model for the story or OLLAMA_MODEL.",
            )

        ollama_messages = build_story_messages(story, request.content)

        try:
            reply = app.state.ollama_client.chat(
                model=used_model,
                messages=ollama_messages,
                options=request.options,
            )
        except OllamaConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except OllamaError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        if not reply.strip():
            raise HTTPException(status_code=502, detail="Ollama returned a blank reply")

        user_message = store.append_message(story_id, "user", request.content)
        assistant_message = store.append_message(story_id, "assistant", reply)
        updated_story = store.get_story(story_id)
        return {
            "story": _story_json(updated_story),
            "model": used_model,
            "user_message": asdict(user_message),
            "assistant_message": asdict(assistant_message),
        }

    @app.post("/api/stories/{story_id}/messages/stream")
    def stream_story_message(story_id: int, request: StoryMessageRequest):
        store = app.state.story_store
        try:
            story = store.get_story(story_id)
        except StoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if not request.content.strip():
            raise HTTPException(status_code=400, detail="content must not be blank")

        request_model = request.model.strip() if request.model else ""
        story_model = story.model.strip() if story.model else ""
        settings_model = app.state.settings.ollama_model
        settings_model = settings_model.strip() if settings_model else ""
        used_model = request_model or story_model or settings_model
        if not used_model:
            raise HTTPException(
                status_code=400,
                detail="No model specified. Set a model for the story or OLLAMA_MODEL.",
            )

        ollama_messages = build_story_messages(story, request.content)

        def sse_event(name: str, data: dict) -> str:
            return f"event: {name}\ndata: {json.dumps(data)}\n\n"

        def generate():
            chunks: list[str] = []
            try:
                for chunk in app.state.ollama_client.chat_stream(
                    model=used_model,
                    messages=ollama_messages,
                    options=request.options,
                ):
                    if chunk:
                        chunks.append(chunk)
                        yield sse_event("delta", {"content": chunk})
            except OllamaError as exc:
                yield sse_event("error", {"detail": str(exc)})
                return

            reply = "".join(chunks)
            if not reply.strip():
                yield sse_event(
                    "error",
                    {"detail": "Ollama returned an empty reply."},
                )
                return

            user_message = store.append_message(story_id, "user", request.content)
            assistant_message = store.append_message(story_id, "assistant", reply)
            updated_story = store.get_story(story_id)
            yield sse_event(
                "done",
                {
                    "story": _story_json(updated_story),
                    "model": used_model,
                    "user_message": asdict(user_message),
                    "assistant_message": asdict(assistant_message),
                },
            )

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/stories/{story_id}/rollback")
    def rollback_story(story_id: int, request: RollbackRequest) -> dict:
        store = app.state.story_store
        try:
            store.rollback_to_message(story_id, request.message_id)
            story = store.get_story(story_id)
            messages = store.list_messages(story_id)
        except StoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except MessageNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "story": _story_json(story),
            "messages": [asdict(message) for message in messages],
        }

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
