"""Story routes: list, create, Surprise me, read, update, delete, auto-memory."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Request

from app import story_bible as story_bible_module
from app.images.vram import release_comfyui_memory_before_chat
from app.llm.ollama import OllamaConnectionError, OllamaError
from app.prompts import (
    VISUAL_STYLES,
    build_auto_memory_messages,
    build_surprise_prompt,
    parse_json_object,
)
from app.routes.common import message_json, resolve_model, story_json
from app.schemas import (
    AutoMemoryRequest,
    CreateStoryRequest,
    GenerateStoryBibleRequest,
    StoryBibleUpdateRequest,
    SurpriseStoryRequest,
    UpdateStoryRequest,
)
from app.storage import StoryNotFoundError
from app.story_bible import (
    STORY_BIBLE_GEN_OPTIONS,
    NarrativeStructure,
    StoryAct,
    StoryBible,
    WorldRule,
    build_story_bible_generation_messages,
    maybe_advance_story_act,
    normalize_structure_mode,
    parse_generated_story_bible,
)

router = APIRouter()


@router.get("/api/stories")
def list_stories(http_request: Request) -> dict:
    return {
        "stories": [
            story_json(story) for story in http_request.app.state.story_store.list_stories()
        ]
    }


def _maybe_copy_player_character(store, story_id: int) -> None:
    profile = store.get_player_profile()
    player_name = profile.name.strip()
    if not player_name:
        return
    existing_names = {
        character.name.strip().casefold()
        for character in store.list_characters(story_id)
    }
    if player_name.casefold() in existing_names:
        return
    store.add_character(
        story_id,
        player_name,
        appearance=profile.appearance,
        notes=profile.notes,
        reference_image_path=profile.reference_image_path,
        role=profile.role or "Player",
    )


def _normalize_image_engine(value: str | None) -> str:
    cleaned = (value or "").strip().lower()
    if cleaned in {"", "sdxl", "flux"}:
        return cleaned
    raise ValueError(f"Unsupported image engine: {value!r}")


@router.post("/api/stories", status_code=201)
def create_story(http_request: Request, request: CreateStoryRequest) -> dict:
    if not request.title.strip():
        raise HTTPException(status_code=400, detail="title must not be blank")
    try:
        structure_mode = normalize_structure_mode(
            request.structure_mode, default=NarrativeStructure.FREEFORM
        )
        image_engine = _normalize_image_engine(request.image_engine)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    initial_bible = ""
    if structure_mode is not NarrativeStructure.FREEFORM:
        initial_bible = StoryBible(structure_mode=structure_mode).to_json()
    store = http_request.app.state.story_store
    story = store.create_story(
        request.title,
        setup_prompt=request.setup_prompt or "",
        story_memory=request.story_memory or "",
        style=request.visual_style or "photorealistic",
        model=request.model or "",
        story_bible=initial_bible,
        image_engine=image_engine,
    )
    if request.characters:
        for item in request.characters:
            name = item.name.strip()
            if not name:
                continue
            store.add_character(
                story.id,
                name,
                appearance=(item.appearance or "").strip(),
                notes=(item.notes or "").strip(),
            )
    _maybe_copy_player_character(store, story.id)
    return {"story": story_json(story)}


@router.post("/api/stories/surprise", status_code=201)
def surprise_story(http_request: Request, request: SurpriseStoryRequest | None = None) -> dict:
    store = http_request.app.state.story_store
    used_model = resolve_model(
        request.model if request else None,
        http_request.app.state.settings.ollama_model,
    )
    if not used_model:
        try:
            installed_models = http_request.app.state.ollama_client.list_models()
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
    raw_structure = (
        request.structure_mode.strip().lower()
        if request and request.structure_mode
        else ""
    )
    if not raw_structure or raw_structure == "auto":
        structure_mode = story_bible_module.choose_auto_structure()
    else:
        try:
            structure_mode = normalize_structure_mode(raw_structure)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    options = request.options if request else None
    story_preferences = (store.get_player_profile().story_preferences or "").strip()
    prompt = build_surprise_prompt(
        concept,
        structure_mode=structure_mode,
        story_preferences=story_preferences,
    )
    release_comfyui_memory_before_chat(http_request.app.state)
    try:
        reply = http_request.app.state.ollama_client.chat(
            model=used_model,
            messages=[{"role": "system", "content": prompt}],
            options=options,
            format="json",
        )
    except OllamaConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    generated = parse_json_object(reply)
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

    raw_bible = generated.get("story_bible")
    parsed_bible = parse_generated_story_bible(
        raw_bible,
        structure_mode=structure_mode,
        fallback_premise="",
    )
    story_bible_json = parsed_bible.to_json()

    try:
        surprise_engine = _normalize_image_engine(
            request.image_engine if request else None
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    story = store.create_story(
        title.strip(),
        setup_prompt=setup_prompt.strip(),
        story_memory=story_memory.strip(),
        style=visual_style,
        model=used_model,
        story_bible=story_bible_json,
        image_engine=surprise_engine,
    )
    for character in characters:
        store.add_character(
            story.id,
            character["name"],
            notes=character["notes"],
            appearance=character["appearance"],
        )
    _maybe_copy_player_character(store, story.id)
    saved_opening = store.append_message(
        story.id, "assistant", opening_message.strip()
    )
    return {
        "story": story_json(story),
        "story_bible": parsed_bible.to_dict(),
        "characters": [
            asdict(character) for character in store.list_characters(story.id)
        ],
        "opening_message": message_json(saved_opening),
    }


@router.get("/api/stories/{story_id}")
def get_story(http_request: Request, story_id: int) -> dict:
    try:
        store = http_request.app.state.story_store
        story = store.get_story(story_id)
        characters = store.list_characters(story_id)
        messages = store.list_messages(story_id)
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "story": story_json(story),
        "characters": [asdict(character) for character in characters],
        "messages": [message_json(message) for message in messages],
    }


@router.patch("/api/stories/{story_id}")
def update_story(http_request: Request, story_id: int, request: UpdateStoryRequest) -> dict:
    store = http_request.app.state.story_store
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
    if "image_engine" in updates:
        try:
            updates["image_engine"] = _normalize_image_engine(updates["image_engine"])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        story = store.update_story(story_id, **updates)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"story": story_json(story)}


@router.post("/api/stories/{story_id}/auto-memory")
def auto_memory(
    http_request: Request,
    story_id: int,
    request: AutoMemoryRequest | None = None,
) -> dict:
    store = http_request.app.state.story_store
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

    options = None
    request_model = None
    if request is not None:
        request_model = request.model
        options = request.options
    used_model = resolve_model(
        request_model,
        story.model,
        http_request.app.state.settings.ollama_model,
    )
    if not used_model:
        raise HTTPException(
            status_code=400,
            detail="No model specified. Set a model for the story or OLLAMA_MODEL.",
        )

    release_comfyui_memory_before_chat(http_request.app.state)
    existing_characters = store.list_characters(story_id)
    ollama_messages = build_auto_memory_messages(
        story, existing_characters, messages
    )

    try:
        reply = http_request.app.state.ollama_client.chat(
            model=used_model,
            messages=ollama_messages,
            options=options,
            format="json",
        )
    except OllamaConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    data = parse_json_object(reply)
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

    raw_characters: list = []
    if isinstance(data.get("characters"), list):
        raw_characters.extend(data["characters"])
    if isinstance(data.get("new_characters"), list):
        raw_characters.extend(data["new_characters"])
    if raw_characters:
        known_characters = list(existing_characters)
        for item in raw_characters:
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
                    notes=item["notes"].strip() if isinstance(item.get("notes"), str) else "",
                    appearance=(
                        item["appearance"].strip()
                        if isinstance(item.get("appearance"), str)
                        else ""
                    ),
                )
                known_characters.append(new_character)

    updated_story = store.get_story(story_id)
    updated_story = maybe_advance_story_act(
        store,
        updated_story,
        http_request.app.state.ollama_client,
        used_model,
    )
    updated_characters = store.list_characters(story_id)
    return {
        "story": story_json(updated_story),
        "characters": [asdict(character) for character in updated_characters],
        "model": used_model,
    }


@router.get("/api/stories/{story_id}/story-bible")
def get_story_bible(http_request: Request, story_id: int) -> dict:
    store = http_request.app.state.story_store
    try:
        story = store.get_story(story_id)
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"story_bible": StoryBible.from_json(story.story_bible).to_dict()}


@router.put("/api/stories/{story_id}/story-bible")
def update_story_bible(
    http_request: Request,
    story_id: int,
    request: StoryBibleUpdateRequest,
) -> dict:
    store = http_request.app.state.story_store
    try:
        story = store.get_story(story_id)
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    existing = StoryBible.from_json(story.story_bible)
    try:
        mode = (
            normalize_structure_mode(
                request.structure_mode, default=NarrativeStructure.FREEFORM
            )
            if "structure_mode" in request.model_fields_set
            else existing.structure_mode
        )
        premise = (
            request.premise or ""
            if "premise" in request.model_fields_set and request.premise is not None
            else existing.premise
        )
        if "acts" in request.model_fields_set and request.acts is not None:
            acts = [StoryAct(a.key, a.name, a.goal) for a in request.acts]
        elif mode == existing.structure_mode:
            acts = existing.acts
        else:
            acts = None
        if "world_rules" in request.model_fields_set and request.world_rules is not None:
            rules = [
                WorldRule(r.text, r.hard_constraint)
                for r in request.world_rules
                if r.text.strip()
            ]
        else:
            rules = existing.world_rules
        current_act = existing.current_act if mode == existing.structure_mode else None
        updated_bible = StoryBible(
            premise=premise,
            structure_mode=mode,
            acts=acts,
            current_act=current_act,
            world_rules=rules,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    updated_story = store.update_story(story_id, story_bible=updated_bible.to_json())
    return {
        "story": story_json(updated_story),
        "story_bible": updated_bible.to_dict(),
    }


@router.post("/api/stories/{story_id}/story-bible/generate")
def generate_story_bible_route(
    http_request: Request,
    story_id: int,
    request: GenerateStoryBibleRequest | None = None,
) -> dict:
    store = http_request.app.state.story_store
    try:
        story = store.get_story(story_id)
        messages = store.list_messages(story_id)
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    used_model = resolve_model(
        request.model if request else None,
        story.model,
        http_request.app.state.settings.ollama_model,
    )
    if not used_model:
        try:
            installed_models = http_request.app.state.ollama_client.list_models()
        except OllamaConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except OllamaError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        used_model = installed_models[0].strip() if installed_models else ""
    if not used_model:
        raise HTTPException(
            status_code=400,
            detail="No model specified. Set a model for the story or OLLAMA_MODEL.",
        )

    raw_structure = (
        request.structure_mode.strip().lower()
        if request and request.structure_mode
        else ""
    )
    if not raw_structure or raw_structure == "auto":
        structure_mode = story_bible_module.choose_auto_structure()
    else:
        try:
            structure_mode = normalize_structure_mode(raw_structure)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    release_comfyui_memory_before_chat(http_request.app.state)
    story_preferences = (store.get_player_profile().story_preferences or "").strip()
    prompt_messages = build_story_bible_generation_messages(
        story,
        messages,
        structure_mode,
        story_preferences=story_preferences,
    )
    options = dict(STORY_BIBLE_GEN_OPTIONS)
    if request and isinstance(request.options, dict):
        options.update(request.options)
    try:
        reply = http_request.app.state.ollama_client.chat(
            model=used_model,
            messages=prompt_messages,
            format="json",
            options=options,
        )
    except OllamaConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    parsed = parse_json_object(reply)
    if parsed is None:
        raise HTTPException(
            status_code=502,
            detail="The model did not return valid JSON for the Story Bible.",
        )
    generated_bible = parse_generated_story_bible(
        parsed,
        structure_mode=structure_mode,
        fallback_premise="",
    )
    updated_story = store.update_story(story_id, story_bible=generated_bible.to_json())
    return {
        "story": story_json(updated_story),
        "story_bible": generated_bible.to_dict(),
        "model": used_model,
    }


@router.delete("/api/stories/{story_id}")
def delete_story(http_request: Request, story_id: int) -> dict:
    try:
        http_request.app.state.story_store.delete_story(story_id)
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": True, "story_id": story_id}
