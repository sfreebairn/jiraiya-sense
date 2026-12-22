"""Pydantic request schemas for the Jiraiya Sense API."""

from __future__ import annotations

from pydantic import BaseModel, Field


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
    structure_mode: str | None = None
    image_engine: str | None = None


class SurpriseStoryRequest(BaseModel):
    concept: str | None = None
    model: str | None = None
    visual_style: str | None = None
    structure_mode: str | None = None
    image_engine: str | None = None
    options: dict | None = None


class UpdateStoryRequest(BaseModel):
    title: str | None = None
    setup_prompt: str | None = None
    story_memory: str | None = None
    visual_style: str | None = None
    model: str | None = None
    image_engine: str | None = None


class StoryMessageRequest(BaseModel):
    content: str
    model: str | None = None
    options: dict | None = None
    reply_length: str | None = None


class UpdateMessageRequest(BaseModel):
    content: str


class GenerateImageRequest(BaseModel):
    model: str | None = None
    checkpoint: str | None = None
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    cfg: float | None = None
    sampler_name: str | None = None
    scheduler: str | None = None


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


class PlayerProfileRequest(BaseModel):
    name: str | None = None
    role: str | None = None
    appearance: str | None = None
    notes: str | None = None
    story_preferences: str | None = None


class StoryActInput(BaseModel):
    key: str
    name: str
    goal: str


class WorldRuleInput(BaseModel):
    text: str
    hard_constraint: bool = True


class StoryBibleUpdateRequest(BaseModel):
    premise: str | None = None
    structure_mode: str | None = None
    acts: list[StoryActInput] | None = None
    world_rules: list[WorldRuleInput] | None = None


class GenerateStoryBibleRequest(BaseModel):
    structure_mode: str | None = None
    model: str | None = None
    options: dict | None = None
