"""FastAPI application for Jiraiya Sense."""

from __future__ import annotations

import json
import re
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
NARRATOR_RULE = (
    "There is a player insert character in this story who represents the user. "
    "Never think, speak, feel, decide, or act on behalf of the user's character. "
    "Only narrate the world, the environment, and the other characters (NPCs), "
    "then stop to let the user decide their own character's thoughts, words, and actions."
)
VISUAL_STYLES = {"photorealistic", "anime", "digital-art", "oil-painting", "watercolor"}


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    model: str | None = None
    options: dict | None = None


class InitialCharacter(BaseModel):
    name: str
    notes: str | None = None
    appearance: str | None = None


class CreateStoryRequest(BaseModel):
    title: str
    setup_prompt: str | None = None
    story_memory: str | None = None
    visual_style: str | None = None
    model: str | None = None
    characters: list[InitialCharacter] | None = None


class SurpriseStoryRequest(BaseModel):
    concept: str | None = None
    model: str | None = None
    visual_style: str | None = None
    options: dict | None = None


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


class AutoMemoryRequest(BaseModel):
    model: str | None = None
    options: dict | None = None


def _story_json(story) -> dict:
    data = asdict(story)
    data["visual_style"] = data.pop("style")
    return data


def _parse_json_object(text: str) -> dict | None:
    if not isinstance(text, str) or not text.strip():
        return None

    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, TypeError, ValueError):
        parsed = None
    else:
        return parsed if isinstance(parsed, dict) else None

    fenced = []
    for match in re.finditer(
        r"```(?:json)?\s*(.*?)```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        fenced.append(match.group(1).strip())

    for candidate in fenced:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed
        return None

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end >= start:
        candidate = text[start:end + 1]
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError, ValueError):
            parsed = None
        if isinstance(parsed, dict):
            return parsed
    return None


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
        sections.append(NARRATOR_RULE)

        ollama_messages: list[dict[str, str]] = [
            {"role": "system", "content": "\n\n".join(sections)}
        ]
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
        if request.characters:
            for item in request.characters:
                name = item.name.strip()
                if not name:
                    continue
                app.state.story_store.add_character(
                    story.id,
                    name,
                    appearance=(item.appearance or "").strip(),
                    notes=(item.notes or "").strip(),
                )
        return {"story": _story_json(story)}

    @app.post("/api/stories/surprise", status_code=201)
    def surprise_story(request: SurpriseStoryRequest | None = None) -> dict:
        store = app.state.story_store
        request_model = request.model.strip() if request and request.model else ""
        settings_model = app.state.settings.ollama_model
        settings_model = settings_model.strip() if settings_model else ""
        used_model = request_model or settings_model
        if not used_model:
            try:
                installed_models = app.state.ollama_client.list_models()
            except OllamaConnectionError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except OllamaError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            used_model = installed_models[0].strip() if installed_models else ""
        if not used_model:
            raise HTTPException(
                status_code=400,
                detail="No model specified. Set 'model' in the request or OLLAMA_MODEL.",
            )

        concept = request.concept.strip() if request and request.concept else ""
        requested_style = (
            request.visual_style.strip().lower()
            if request and request.visual_style
            else ""
        )
        options = request.options if request else None
        if concept:
            premise_instruction = (
                f"Build the story around this genre or concept: {concept}"
            )
        else:
            premise_instruction = (
                "Invent an original genre, setting, and premise yourself from scratch. "
                "Choose any genre; do not rely on a user concept."
            )
        prompt = "\n\n".join(
            (
                "Create a complete, playable story. Reply with ONLY a single JSON object "
                "and nothing else, with these keys: \"title\" (a short, non-empty string), "
                "\"setup_prompt\" (story setup and narrator instructions as a string), "
                "\"story_memory\" (concise starting Story Memory as a string), "
                "\"visual_style\" (one of photorealistic, anime, digital-art, oil-painting, "
                "watercolor), \"characters\" (an array of objects with string fields "
                "\"name\", \"notes\", and \"appearance\"; it may be empty), and "
                "\"opening_message\" (a non-empty narrator opening scene as a string). "
                "Use valid JSON with double-quoted strings.",
                premise_instruction,
                "The story has a player insert character who represents the user. "
                "The opening_message must set the scene, introduce other characters and "
                "story hooks without thinking, speaking, feeling, deciding, or acting for "
                "the user's character. Leave room for the user's first move.\n\n"
                + NARRATOR_RULE,
            )
        )
        try:
            reply = app.state.ollama_client.chat(
                model=used_model,
                messages=[{"role": "system", "content": prompt}],
                options=options,
                format="json",
            )
        except OllamaConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except OllamaError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        generated = _parse_json_object(reply)
        title = generated.get("title") if generated else None
        opening_message = generated.get("opening_message") if generated else None
        if (
            not isinstance(title, str)
            or not title.strip()
            or not isinstance(opening_message, str)
            or not opening_message.strip()
        ):
            raise HTTPException(
                status_code=502,
                detail="The model did not return a usable story. Try Surprise me again.",
            )

        setup_prompt = generated.get("setup_prompt")
        if not isinstance(setup_prompt, str):
            setup_prompt = ""
        story_memory = generated.get("story_memory")
        if not isinstance(story_memory, str):
            story_memory = ""
        model_style = generated.get("visual_style")
        model_style = model_style.strip().lower() if isinstance(model_style, str) else ""
        visual_style = (
            requested_style
            if requested_style in VISUAL_STYLES
            else model_style if model_style in VISUAL_STYLES else "photorealistic"
        )

        characters = []
        generated_characters = generated.get("characters")
        if isinstance(generated_characters, list):
            for item in generated_characters:
                if not isinstance(item, dict):
                    continue
                name = item.get("name")
                if not isinstance(name, str) or not name.strip():
                    continue
                notes = item.get("notes")
                appearance = item.get("appearance")
                characters.append(
                    {
                        "name": name.strip(),
                        "notes": notes.strip() if isinstance(notes, str) else "",
                        "appearance": (
                            appearance.strip() if isinstance(appearance, str) else ""
                        ),
                    }
                )

        story = store.create_story(
            title.strip(),
            setup_prompt=setup_prompt.strip(),
            story_memory=story_memory.strip(),
            style=visual_style,
            model=used_model,
        )
        for character in characters:
            store.add_character(
                story.id,
                character["name"],
                notes=character["notes"],
                appearance=character["appearance"],
            )
        saved_opening = store.append_message(
            story.id, "assistant", opening_message.strip()
        )
        return {
            "story": _story_json(story),
            "characters": [
                asdict(character) for character in store.list_characters(story.id)
            ],
            "opening_message": asdict(saved_opening),
        }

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

    @app.post("/api/stories/{story_id}/auto-memory")
    def auto_memory(
        story_id: int,
        request: AutoMemoryRequest | None = None,
    ) -> dict:
        store = app.state.story_store
        try:
            story = store.get_story(story_id)
        except StoryNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        messages = store.list_messages(story_id)
        if not messages:
            raise HTTPException(
                status_code=400,
                detail="Cannot auto-update memory for a story with no messages.",
            )

        request_model = ""
        options = None
        if request is not None:
            request_model = request.model.strip() if request.model else ""
            options = request.options
        story_model = story.model.strip() if story.model else ""
        settings_model = app.state.settings.ollama_model
        settings_model = settings_model.strip() if settings_model else ""
        used_model = request_model or story_model or settings_model
        if not used_model:
            raise HTTPException(
                status_code=400,
                detail="No model specified. Set a model for the story or OLLAMA_MODEL.",
            )

        existing_characters = store.list_characters(story_id)
        system_sections = [
            "You extract concise, pinned Story Memory and character profiles "
            "from a roleplay conversation.",
            "Keep existing character names exactly as they are. Keep facts "
            "already pinned unless the conversation clearly updates them.",
            "Reply with ONLY a single JSON object and nothing else: no "
            "markdown fences, no commentary before or after it.",
            'The JSON object must have exactly two keys: "story_memory" '
            "(a string with the concise updated pinned summary) and "
            '"characters" (an array of objects, one per character, each with '
            'the string fields "name", "notes", and "appearance"). Shape: '
            '{"story_memory":"...","characters":[{"name":"...","notes":"...","appearance":"..."}]}',
            'If there are no characters, use an empty array for "characters". '
            "Every value must be valid JSON with double-quoted strings.",
        ]
        if story.setup_prompt.strip():
            system_sections.append("Story setup:\n" + story.setup_prompt.strip())
        if story.story_memory.strip():
            system_sections.append(
                "Existing story memory:\n" + story.story_memory.strip()
            )
        if existing_characters:
            character_lines = []
            for character in existing_characters:
                details = []
                if character.appearance.strip():
                    details.append("appearance: " + character.appearance.strip())
                if character.notes.strip():
                    details.append("notes: " + character.notes.strip())
                character_lines.append(
                    "- " + character.name
                    + (": " + "; ".join(details) if details else "")
                )
            system_sections.append("Existing characters:\n" + "\n".join(character_lines))

        transcript = "\n".join(
            f"{message.role}: {message.content}" for message in messages
        )
        ollama_messages = [
            {"role": "system", "content": "\n\n".join(system_sections)},
            {
                "role": "user",
                "content": "Conversation transcript:\n"
                + transcript
                + "\n\nReturn ONLY the JSON object described above.",
            },
        ]

        try:
            reply = app.state.ollama_client.chat(
                model=used_model,
                messages=ollama_messages,
                options=options,
                format="json",
            )
        except OllamaConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except OllamaError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        data = _parse_json_object(reply)
        if data is None:
            raise HTTPException(
                status_code=502,
                detail="The model did not return valid JSON for memory.",
            )

        story_memory = data.get("story_memory")
        if isinstance(story_memory, str) and story_memory.strip():
            story = store.update_story(
                story_id,
                story_memory=story_memory.strip(),
            )

        characters = data.get("characters")
        if isinstance(characters, list):
            known_characters = list(existing_characters)
            for item in characters:
                if not isinstance(item, dict):
                    continue
                name = item.get("name")
                if not isinstance(name, str) or not name.strip():
                    continue
                name = name.strip()

                existing = next(
                    (
                        character
                        for character in known_characters
                        if character.name.strip().casefold() == name.casefold()
                    ),
                    None,
                )
                if existing is not None:
                    updates = {}
                    if isinstance(item.get("notes"), str):
                        updates["notes"] = item["notes"]
                    if isinstance(item.get("appearance"), str):
                        updates["appearance"] = item["appearance"]
                    if updates:
                        store.update_character(existing.id, **updates)
                else:
                    new_character = store.add_character(
                        story_id,
                        name=name,
                        notes=item["notes"] if isinstance(item.get("notes"), str) else "",
                        appearance=(
                            item["appearance"]
                            if isinstance(item.get("appearance"), str)
                            else ""
                        ),
                    )
                    known_characters.append(new_character)

        updated_story = store.get_story(story_id)
        updated_characters = store.list_characters(story_id)
        return {
            "story": _story_json(updated_story),
            "characters": [asdict(character) for character in updated_characters],
            "model": used_model,
        }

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
