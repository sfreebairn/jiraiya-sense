"""Shared helpers for the Jiraiya Sense API routes."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import HTTPException

from app.storage import StoryNotFoundError
from app.story_bible import StoryBible

__all__ = [
    "story_json",
    "message_json",
    "resolve_model",
    "require_character_in_story",
]


def story_json(story) -> dict:
    data = asdict(story)
    data["visual_style"] = data.pop("style")
    raw_bible = data.pop("story_bible", "")
    bible = StoryBible.from_json(raw_bible)
    if not bible.is_empty():
        data["story_bible"] = bible.to_dict()
    image_engine = (data.pop("image_engine", "") or "").strip()
    if image_engine:
        data["image_engine"] = image_engine
    return data


def message_json(message) -> dict:
    """Serialize a chat message.

    image_prompt and image_references are included only when saved, so
    messages without a generated photo keep their original response shape.
    """
    data = asdict(message)
    if data.get("image_prompt") is None:
        data.pop("image_prompt", None)
    if data.get("image_references") is None:
        data.pop("image_references", None)
    return data


def resolve_model(*candidates: str | None) -> str:
    """Return the first non-blank model name, stripped, or an empty string."""
    for candidate in candidates:
        model = candidate.strip() if candidate else ""
        if model:
            return model
    return ""


def require_character_in_story(store, story_id: int, character_id: int):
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
