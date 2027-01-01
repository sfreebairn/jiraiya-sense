"""Character reference portrait and global player profile routes."""

from __future__ import annotations

import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from app.images.comfyui import ComfyUIConnectionError, ComfyUIError
from app.images.uploads import (
    MAX_PORTRAIT_BYTES,
    _convert_to_png,
    _read_portrait_upload,
    _save_portrait_bytes,
    _validate_and_normalize_portrait,
)
from app.images.vram import VRAMBusyError
from app.prompts import style_prompt_prefix
from app.routes.common import require_character_in_story, resolve_model
from app.routes.images import (
    DEFAULT_NEGATIVE_PROMPT,
    IMAGE_FILENAME,
    _flux_generate_options,
    _setting,
    _supports_keyword,
)
from app.schemas import PlayerProfileRequest
from app.storage import StoryNotFoundError

router = APIRouter()


def _portrait_url(filename: str | None) -> str | None:
    if not filename:
        return None
    if filename.startswith("/"):
        return filename
    return f"/api/images/{filename}"


def _player_profile_json(profile) -> dict:
    ref = profile.reference_image_path
    url = _portrait_url(ref)
    return {
        "player_profile": {
            "name": profile.name,
            "role": profile.role or "Player",
            "appearance": profile.appearance,
            "notes": profile.notes,
            "story_preferences": getattr(profile, "story_preferences", "") or "",
            "reference_image_path": ref,
            "reference_image_url": url,
        },
        "reference_image_url": url,
    }


def _build_portrait_prompt(
    style: str,
    name: str,
    appearance: str,
    role: str = "",
    notes: str = "",
) -> str:
    if appearance and appearance.strip():
        subject = appearance.strip()
    else:
        subject = ", ".join(
            part.strip() for part in (name, role, notes) if part and part.strip()
        )
    prefix = style_prompt_prefix(style)
    parts = [part for part in (prefix, "character portrait, head and shoulders", subject) if part]
    return ", ".join(parts)


def _maybe_delete_unreferenced_portrait(store, images_dir: str | Path, filename: str | None) -> None:
    if not filename or not IMAGE_FILENAME.fullmatch(filename):
        return
    if store.is_image_referenced(filename):
        return
    root = Path(images_dir).resolve()
    target = (root / filename).resolve()
    if target.is_relative_to(root) and target.is_file():
        try:
            target.unlink()
        except OSError:
            pass


def _render_portrait_image(
    app,
    positive_prompt: str,
    unload_model: str,
    *,
    story_id: int | None = None,
    image_engine: str = "",
) -> bytes:
    settings = app.state.settings
    checkpoint = resolve_model(getattr(settings, "comfyui_checkpoint", "")) or None
    effective_engine = (
        (image_engine or "").strip().lower()
        if (image_engine or "").strip().lower() in {"sdxl", "flux"}
        else _setting(settings, "comfyui_engine", "sdxl").lower()
    )
    flux_options = (
        _flux_generate_options(settings, app.state.comfyui_client)
        if effective_engine == "flux"
        else {}
    )
    auto_hyper_steps = flux_options.pop("_auto_hyper_steps", None)
    width = _setting(settings, "comfyui_width", 768)
    height = _setting(settings, "comfyui_height", 768)
    steps = (
        auto_hyper_steps
        if effective_engine == "flux" and auto_hyper_steps is not None
        else (
            _setting(settings, "comfyui_flux_steps", 18)
            if effective_engine == "flux"
            else _setting(settings, "comfyui_steps", 20)
        )
    )
    cfg = _setting(settings, "comfyui_cfg", 7.0)
    sampler_name = _setting(settings, "comfyui_sampler", "euler")
    scheduler = _setting(settings, "comfyui_scheduler", "normal")

    progress = getattr(app.state, "image_progress", None)
    progress_token = progress.begin(story_id, None) if progress is not None else None
    if progress is not None and progress_token is None:
        raise HTTPException(
            status_code=409,
            detail="Another image generation job is already running",
        )

    def run_comfyui() -> bytes:
        if progress is not None:
            progress.set_stage(progress_token, "rendering", total_steps=steps)
        generate_image = app.state.comfyui_client.generate_image
        options = {
            "checkpoint": checkpoint,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
        }
        if progress is not None and _supports_keyword(generate_image, "progress_callback"):
            options["progress_callback"] = (
                lambda step, total: progress.set_render_step(progress_token, step, total)
            )
        if effective_engine == "flux":
            options.update(flux_options)
        return generate_image(
            positive_prompt,
            DEFAULT_NEGATIVE_PROMPT,
            **{
                key: value
                for key, value in options.items()
                if _supports_keyword(generate_image, key)
            },
        )

    try:
        if progress is not None:
            progress.set_stage(progress_token, "unloading")
        try:
            png_bytes = app.state.vram_manager.run_image_job(
                app.state.ollama_client,
                unload_model,
                run_comfyui,
                comfyui_client=app.state.comfyui_client,
            )
        except VRAMBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ComfyUIConnectionError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"ComfyUI is not reachable at {settings.comfyui_url}: {exc}",
            ) from exc
        except ComfyUIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        if progress is not None:
            progress.set_stage(progress_token, "saving")
        return png_bytes
    finally:
        if progress is not None:
            progress.finish(progress_token)


# ---------------------------------------------------------------------------
# Character reference portraits (A2, A3, A4)
# ---------------------------------------------------------------------------


@router.post("/api/stories/{story_id}/characters/{character_id}/portrait")
def generate_character_portrait(
    http_request: Request,
    story_id: int,
    character_id: int,
) -> dict:
    app = http_request.app
    store = app.state.story_store
    character = require_character_in_story(store, story_id, character_id)
    try:
        story = store.get_story(story_id)
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    role = store.get_character_role(character_id)
    positive_prompt = _build_portrait_prompt(
        story.style,
        character.name,
        character.appearance,
        role=role,
        notes=character.notes,
    )
    unload_model = resolve_model(story.model, app.state.settings.ollama_model)
    png_bytes = _render_portrait_image(
        app,
        positive_prompt,
        unload_model,
        story_id=story_id,
        image_engine=getattr(story, "image_engine", ""),
    )

    old_path = character.reference_image_path
    filename = f"portrait_s{story_id}_c{character_id}_{uuid.uuid4().hex[:8]}.png"
    _save_portrait_bytes(app.state.settings.images_dir, filename, png_bytes)
    updated = store.update_character(character_id, reference_image_path=filename)
    _maybe_delete_unreferenced_portrait(store, app.state.settings.images_dir, old_path)
    return {
        "character": asdict(updated),
        "reference_image_url": f"/api/images/{filename}",
    }


@router.post("/api/stories/{story_id}/characters/{character_id}/portrait/upload")
async def upload_character_portrait(
    http_request: Request,
    story_id: int,
    character_id: int,
) -> dict:
    app = http_request.app
    store = app.state.story_store
    character = require_character_in_story(store, story_id, character_id)

    png_bytes = await _read_portrait_upload(http_request)
    old_path = character.reference_image_path
    filename = f"portrait_s{story_id}_c{character_id}_{uuid.uuid4().hex[:8]}.png"
    _save_portrait_bytes(app.state.settings.images_dir, filename, png_bytes)
    updated = store.update_character(character_id, reference_image_path=filename)
    _maybe_delete_unreferenced_portrait(store, app.state.settings.images_dir, old_path)
    return {
        "character": asdict(updated),
        "reference_image_url": f"/api/images/{filename}",
    }


@router.delete("/api/stories/{story_id}/characters/{character_id}/portrait")
def remove_character_portrait(
    http_request: Request,
    story_id: int,
    character_id: int,
) -> dict:
    app = http_request.app
    store = app.state.story_store
    character = require_character_in_story(store, story_id, character_id)
    old_path = character.reference_image_path
    updated = store.update_character(character_id, reference_image_path=None)
    _maybe_delete_unreferenced_portrait(store, app.state.settings.images_dir, old_path)
    return {"character": asdict(updated)}


# ---------------------------------------------------------------------------
# Global player profile (B2)
# ---------------------------------------------------------------------------


@router.get("/api/player-profile")
def get_player_profile(http_request: Request) -> dict:
    profile = http_request.app.state.story_store.get_player_profile()
    return _player_profile_json(profile)


@router.put("/api/player-profile")
def save_player_profile(http_request: Request, request: PlayerProfileRequest) -> dict:
    store = http_request.app.state.story_store
    kwargs = {}
    for field_name in ("name", "role", "appearance", "notes", "story_preferences"):
        if field_name in request.model_fields_set:
            value = getattr(request, field_name)
            if value is not None:
                kwargs[field_name] = value
    profile = store.save_player_profile(**kwargs)
    return _player_profile_json(profile)


@router.post("/api/player-profile/portrait")
def generate_player_profile_portrait(http_request: Request) -> dict:
    app = http_request.app
    store = app.state.story_store
    profile = store.get_player_profile()
    if not (profile.name.strip() or profile.appearance.strip() or profile.notes.strip()):
        raise HTTPException(
            status_code=400,
            detail="Set a name, appearance, or notes before generating a player portrait.",
        )
    positive_prompt = _build_portrait_prompt(
        "photorealistic",
        profile.name,
        profile.appearance,
        role=profile.role,
        notes=profile.notes,
    )
    unload_model = resolve_model(app.state.settings.ollama_model)
    png_bytes = _render_portrait_image(app, positive_prompt, unload_model)

    old_path = profile.reference_image_path
    filename = f"portrait_player_{uuid.uuid4().hex[:8]}.png"
    _save_portrait_bytes(app.state.settings.images_dir, filename, png_bytes)
    updated = store.set_player_profile_portrait(filename)
    _maybe_delete_unreferenced_portrait(store, app.state.settings.images_dir, old_path)
    return _player_profile_json(updated)


@router.post("/api/player-profile/portrait/upload")
async def upload_player_profile_portrait(http_request: Request) -> dict:
    app = http_request.app
    store = app.state.story_store
    profile = store.get_player_profile()
    png_bytes = await _read_portrait_upload(http_request)

    old_path = profile.reference_image_path
    filename = f"portrait_player_{uuid.uuid4().hex[:8]}.png"
    _save_portrait_bytes(app.state.settings.images_dir, filename, png_bytes)
    updated = store.set_player_profile_portrait(filename)
    _maybe_delete_unreferenced_portrait(store, app.state.settings.images_dir, old_path)
    return _player_profile_json(updated)


@router.delete("/api/player-profile/portrait")
def remove_player_profile_portrait(http_request: Request) -> dict:
    app = http_request.app
    store = app.state.story_store
    profile = store.get_player_profile()
    old_path = profile.reference_image_path
    updated = store.set_player_profile_portrait(None)
    _maybe_delete_unreferenced_portrait(store, app.state.settings.images_dir, old_path)
    return _player_profile_json(updated)
