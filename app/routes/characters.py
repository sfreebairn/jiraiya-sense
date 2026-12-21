"""Character routes for a story's cast."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Request

from app.routes.common import require_character_in_story
from app.schemas import CreateCharacterRequest, UpdateCharacterRequest
from app.storage import CharacterNotFoundError, StoryNotFoundError

router = APIRouter()


@router.get("/api/stories/{story_id}/characters")
def list_characters(http_request: Request, story_id: int) -> dict:
    try:
        characters = http_request.app.state.story_store.list_characters(story_id)
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"characters": [asdict(character) for character in characters]}


@router.post("/api/stories/{story_id}/characters", status_code=201)
def create_character(http_request: Request, story_id: int, request: CreateCharacterRequest) -> dict:
    if not request.name.strip():
        raise HTTPException(status_code=400, detail="name must not be blank")
    try:
        character = http_request.app.state.story_store.add_character(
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


@router.patch("/api/stories/{story_id}/characters/{character_id}")
def update_character(
    http_request: Request,
    story_id: int,
    character_id: int,
    request: UpdateCharacterRequest,
) -> dict:
    require_character_in_story(
        http_request.app.state.story_store, story_id, character_id
    )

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
        character = http_request.app.state.story_store.update_character(
            character_id,
            **updates,
        )
    except CharacterNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"character": asdict(character)}


@router.delete("/api/stories/{story_id}/characters/{character_id}")
def delete_character(http_request: Request, story_id: int, character_id: int) -> dict:
    require_character_in_story(
        http_request.app.state.story_store, story_id, character_id
    )
    try:
        http_request.app.state.story_store.delete_character(character_id)
    except CharacterNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": True, "character_id": character_id}
