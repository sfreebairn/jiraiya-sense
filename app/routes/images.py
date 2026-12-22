"""Local image generation, health, and image-serving routes."""

from __future__ import annotations

import inspect
import logging
import re
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from app.images.comfyui import ComfyUIConnectionError, ComfyUIError
from app.images.vram import VRAMBusyError, release_comfyui_memory_before_chat
from app.llm.ollama import OllamaConnectionError, OllamaError
from app.prompts import (
    build_scene_image_prompt_messages,
    finalize_scene_prompt,
    multi_person_negative_prompt,
    parse_image_prompt_response,
    resolve_visible_scene_characters,
    scene_cast_characters,
    scene_person_count,
)
from app.routes.common import message_json, resolve_model
from app.schemas import GenerateImageRequest
from app.storage import MessageNotFoundError, StoryNotFoundError

router = APIRouter()
DEFAULT_NEGATIVE_PROMPT = "blurry, low quality, deformed, extra limbs, text, watermark, signature"
# Keeps the prompt reply short and discourages repetition loops.
IMAGE_PROMPT_OPTIONS = {"num_predict": 220, "repeat_penalty": 1.2, "temperature": 0.6}
logger = logging.getLogger(__name__)


def is_repeat_abort(exc):
    # True for the Ollama 'prediction aborted, token repeat limit reached' error.
    # Ollama's strict JSON grammar can trap some models in a whitespace/token
    # repeat loop until generation is aborted with HTTP 500.
    text = str(exc).lower()
    return "token repeat limit" in text or "prediction aborted" in text


def _setting(settings, name, default):
    value = getattr(settings, name, default)
    return default if value is None or value == "" else value


IMAGE_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.png$")


def _supports_keyword(method, name: str) -> bool:
    try:
        parameters = inspect.signature(method).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        (
            parameter.name == name
            and parameter.kind is not inspect.Parameter.POSITIONAL_ONLY
        )
        or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


HYPER_FLUX_8STEP_LORA = "Hyper-FLUX.1-dev-8steps-lora.safetensors"


def _flux_generate_options(settings, comfyui_client=None) -> dict:
    configured_lora = (getattr(settings, "comfyui_flux_lora", "") or "").strip()
    lora_strength = _setting(settings, "comfyui_flux_lora_strength", 0.85)
    auto_hyper = False
    if not configured_lora and comfyui_client is not None:
        list_loras = getattr(comfyui_client, "list_loras", None)
        if callable(list_loras):
            try:
                installed_loras = list_loras() or []
            except Exception:
                installed_loras = []
            if HYPER_FLUX_8STEP_LORA in installed_loras:
                configured_lora = HYPER_FLUX_8STEP_LORA
                lora_strength = 0.125
                auto_hyper = True
    return {
        "engine": "flux",
        "flux_unet": (getattr(settings, "comfyui_flux_unet", "") or "").strip() or None,
        "flux_clip_t5": _setting(
            settings, "comfyui_flux_clip_t5", "t5-v1_1-xxl-encoder-Q4_K_M.gguf"
        ),
        "flux_clip_l": _setting(settings, "comfyui_flux_clip_l", "clip_l.safetensors"),
        "flux_vae": _setting(settings, "comfyui_flux_vae", "ae.safetensors"),
        "flux_guidance": _setting(settings, "comfyui_flux_guidance", 3.5),
        "flux_lora": configured_lora or None,
        "flux_lora_strength": lora_strength,
        "_auto_hyper_steps": 8 if auto_hyper else None,
    }


@router.get("/api/images/health")
def image_health(http_request: Request) -> dict:
    settings = http_request.app.state.settings
    configured_checkpoint = settings.comfyui_checkpoint.strip()
    engine = _setting(settings, "comfyui_engine", "sdxl").lower()
    configured_flux_unet = (getattr(settings, "comfyui_flux_unet", "") or "").strip()
    try:
        client = http_request.app.state.comfyui_client
        client.health()
        checkpoints = client.list_checkpoints()
        ip_check = getattr(client, "ip_adapter_available", None)
        ip_adapter_ok = False
        if callable(ip_check):
            try:
                ip_adapter_ok = bool(ip_check())
            except Exception:
                ip_adapter_ok = False
        flux_check = getattr(client, "flux_available", None)
        flux_ok = False
        if callable(flux_check):
            try:
                flux_ok = bool(flux_check())
            except Exception:
                flux_ok = False
        flux_list_fn = getattr(client, "list_flux_unets", None)
        flux_unets: list[str] = []
        if callable(flux_list_fn):
            try:
                flux_unets = list(flux_list_fn())
            except Exception:
                flux_unets = []
        return {
            "available": True,
            "url": settings.comfyui_url,
            "engine": engine,
            "checkpoints": checkpoints,
            "selected_checkpoint": configured_checkpoint or (checkpoints[0] if checkpoints else ""),
            "ip_adapter_available": ip_adapter_ok,
            "flux_available": flux_ok,
            "flux_unets": flux_unets,
            "selected_flux_unet": configured_flux_unet or (flux_unets[0] if flux_unets else ""),
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "url": settings.comfyui_url,
            "engine": engine,
            "checkpoints": [],
            "selected_checkpoint": configured_checkpoint,
            "ip_adapter_available": False,
            "flux_available": False,
            "flux_unets": [],
            "selected_flux_unet": configured_flux_unet,
            "error": str(exc) or "ComfyUI is unavailable",
        }


@router.get("/api/images/progress")
def image_progress(http_request: Request) -> dict:
    return http_request.app.state.image_progress.snapshot()


@router.post("/api/stories/{story_id}/messages/{message_id}/image")
def generate_message_image(
    http_request: Request,
    story_id: int,
    message_id: int,
    request: GenerateImageRequest | None = None,
) -> dict:
    app = http_request.app
    store = app.state.story_store
    try:
        story = store.get_story(story_id)
        messages = store.list_messages(story_id)
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    target_index = next((index for index, message in enumerate(messages) if message.id == message_id), None)
    if target_index is None:
        raise HTTPException(status_code=404, detail=f"Message {message_id} not found in story {story_id}")
    target_message = messages[target_index]

    used_model = resolve_model(
        request.model if request else None,
        story.model,
        app.state.settings.ollama_model,
    )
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
            detail="No model specified. Set a model for the story or OLLAMA_MODEL.",
        )

    progress = app.state.image_progress
    progress_token = progress.begin(story_id, message_id)
    if progress_token is None:
        raise HTTPException(status_code=409, detail="Another image generation job is already running")

    try:
        # A previous photo may have left ComfyUI's checkpoint in VRAM; free it so
        # Ollama has the full GPU while it writes the image prompt.
        release_comfyui_memory_before_chat(app.state)
        fallback_reason = None
        fallback_reply_preview = None

        recent_messages = messages[max(0, target_index - 5) : target_index + 1]
        recent_context = messages[max(0, target_index - 5) : target_index]
        characters = store.list_characters(story_id)
        player_character_ids = {
            character.id
            for character in characters
            if store.get_character_role(character.id).strip()
        }
        story_engine = (getattr(story, "image_engine", "") or "").strip().lower()
        image_engine = (
            story_engine
            if story_engine in {"sdxl", "flux"}
            else _setting(app.state.settings, "comfyui_engine", "sdxl").lower()
        )
        prompt_messages = build_scene_image_prompt_messages(
            story,
            characters,
            recent_messages,
            target_message,
            player_character_ids=player_character_ids,
            engine=image_engine,
        )
        try:
            reply = app.state.ollama_client.chat(
                model=used_model,
                messages=prompt_messages,
                format="json",
                options=dict(IMAGE_PROMPT_OPTIONS),
            )
        except OllamaConnectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except OllamaError as exc:
            if not is_repeat_abort(exc):
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            # Retry once without the JSON grammar. If that also fails, draw from
            # the scene fallback prompt instead of failing the photo.
            logger.warning(
                "Image prompt generation hit Ollama repeat abort (%s); retrying without JSON format",
                exc,
            )
            try:
                reply = app.state.ollama_client.chat(
                    model=used_model,
                    messages=prompt_messages,
                    options=dict(IMAGE_PROMPT_OPTIONS),
                )
            except OllamaConnectionError as retry_exc:
                raise HTTPException(status_code=503, detail=str(retry_exc)) from retry_exc
            except OllamaError as retry_exc:
                if not is_repeat_abort(retry_exc):
                    raise HTTPException(status_code=502, detail=str(retry_exc)) from retry_exc
                logger.warning(
                    "Image prompt retry also hit Ollama repeat abort (%s); using the scene fallback prompt",
                    retry_exc,
                )
                reply = ""
                fallback_reason = "both Ollama prompt attempts aborted"
                fallback_reply_preview = "<no reply>"

        generated = parse_image_prompt_response(reply)
        positive = generated.get("positive_prompt") if generated else None
        negative = generated.get("negative_prompt") if generated else None
        if isinstance(positive, str) and positive.strip():
            from_model = True
            positive_prompt = positive.strip()
            negative_prompt = negative.strip() if isinstance(negative, str) else DEFAULT_NEGATIVE_PROMPT
        else:
            from_model = False
            reason = fallback_reason or "Ollama reply was empty or unusable"
            preview = fallback_reply_preview
            if preview is None:
                preview = reply if isinstance(reply, str) else str(reply)
            logger.warning(
                "Using scene fallback prompt (%s); Ollama reply preview: %r",
                reason,
                preview[:200],
            )
            positive_prompt = target_message.content.strip()
            negative_prompt = DEFAULT_NEGATIVE_PROMPT
        candidate_characters = scene_cast_characters(
            characters,
            target_message,
            recent_messages,
            player_character_ids=player_character_ids,
        )
        visible_characters = resolve_visible_scene_characters(
            candidate_characters,
            generated,
            positive_prompt,
            from_model=from_model,
            player_character_ids=player_character_ids,
            all_characters=characters,
        )
        positive_prompt = finalize_scene_prompt(
            positive_prompt,
            story,
            visible_characters,
            target_message,
            from_model=from_model,
            recent_messages=recent_context,
            player_character_ids=player_character_ids,
            engine=image_engine,
        )

        if (
            scene_person_count(
                target_message.content,
                positive_prompt,
                visible_characters,
                player_character_ids=player_character_ids,
            )
            >= 2
        ):
            negative_prompt = multi_person_negative_prompt(negative_prompt)

        checkpoint = resolve_model(
            request.checkpoint if request else None,
            app.state.settings.comfyui_checkpoint,
        ) or None
        settings = app.state.settings
        width = request.width if request and request.width is not None else _setting(settings, "comfyui_width", 768)
        height = request.height if request and request.height is not None else _setting(settings, "comfyui_height", 768)
        flux_options = (
            _flux_generate_options(settings, app.state.comfyui_client)
            if image_engine == "flux"
            else {}
        )
        auto_hyper_steps = flux_options.pop("_auto_hyper_steps", None)
        default_steps = (
            auto_hyper_steps
            if image_engine == "flux" and auto_hyper_steps is not None
            else (
                _setting(settings, "comfyui_flux_steps", 18)
                if image_engine == "flux"
                else _setting(settings, "comfyui_steps", 20)
            )
        )
        steps = request.steps if request and request.steps is not None else default_steps
        cfg = request.cfg if request and request.cfg is not None else _setting(settings, "comfyui_cfg", 7.0)
        sampler_name = (
            request.sampler_name
            if request and request.sampler_name
            else _setting(settings, "comfyui_sampler", "euler")
        )
        scheduler = (
            request.scheduler
            if request and request.scheduler
            else _setting(settings, "comfyui_scheduler", "normal")
        )

        ip_adapter_result: dict[str, object] = {
            "used": [],
            "skipped": [],
            "status": "no_portraits",
        }

        def run_comfyui() -> bytes:
            progress.set_stage(progress_token, "rendering", total_steps=steps)
            client = app.state.comfyui_client
            generate_image = client.generate_image
            generate_options = {
                "checkpoint": checkpoint,
                "width": width,
                "height": height,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
            }
            if _supports_keyword(generate_image, "progress_callback"):
                generate_options["progress_callback"] = (
                    lambda step, total: progress.set_render_step(progress_token, step, total)
                )
            if image_engine == "flux":
                for key, value in flux_options.items():
                    if _supports_keyword(generate_image, key):
                        generate_options[key] = value

            image_root = Path(app.state.settings.images_dir).resolve()
            portrait_entries: list[tuple[str, Path]] = []
            for character in visible_characters:
                ref = getattr(character, "reference_image_path", None)
                if not ref or not IMAGE_FILENAME.fullmatch(ref):
                    continue
                candidate = (image_root / ref).resolve()
                if candidate.is_relative_to(image_root) and candidate.is_file():
                    portrait_entries.append((character.name, candidate))

            if portrait_entries and image_engine == "flux":
                ip_adapter_result["status"] = "unsupported_engine"
                ip_adapter_result["skipped"] = [name for name, _ in portrait_entries]
            elif portrait_entries:
                portrait_names = [name for name, _ in portrait_entries]
                ip_adapter_available = getattr(client, "ip_adapter_available", None)
                upload_image = getattr(client, "upload_image", None)
                if not (
                    _supports_keyword(generate_image, "reference_images")
                    and callable(ip_adapter_available)
                    and callable(upload_image)
                ):
                    ip_adapter_result["status"] = "unavailable"
                    ip_adapter_result["skipped"] = portrait_names
                else:
                    available = False
                    check_failed = False
                    try:
                        available = bool(ip_adapter_available())
                    except Exception as exc:
                        check_failed = True
                        logger.warning(
                            "IP-Adapter availability check failed; falling back to text-only generation: %s",
                            exc,
                        )
                    if check_failed:
                        ip_adapter_result["status"] = "check_failed"
                        ip_adapter_result["skipped"] = portrait_names
                    elif not available:
                        logger.warning(
                            "Reference portrait(s) for %s skipped because ComfyUI IP-Adapter nodes "
                            "(IPAdapterUnifiedLoader / IPAdapterAdvanced) are not available; "
                            "run setup.bat and restart ComfyUI",
                            ", ".join(portrait_names),
                        )
                        ip_adapter_result["status"] = "unavailable"
                        ip_adapter_result["skipped"] = portrait_names
                    else:
                        uploaded_refs: list[str] = []
                        try:
                            for _, portrait_path in portrait_entries:
                                uploaded_refs.append(upload_image(portrait_path))
                        except Exception as exc:
                            logger.warning(
                                "Portrait upload for IP-Adapter failed; falling back to text-only generation: %s",
                                exc,
                            )
                            uploaded_refs = []
                        if uploaded_refs:
                            generate_options["reference_images"] = uploaded_refs
                            ip_adapter_result["status"] = "used"
                            ip_adapter_result["used"] = portrait_names
                            logger.info(
                                "Using IP-Adapter reference portrait(s) for story %s message %s: %s",
                                story_id,
                                message_id,
                                ", ".join(portrait_names),
                            )
                        else:
                            ip_adapter_result["status"] = "upload_failed"
                            ip_adapter_result["skipped"] = portrait_names

            return generate_image(positive_prompt, negative_prompt, **generate_options)

        progress.set_stage(progress_token, "unloading")
        try:
            png_bytes = app.state.vram_manager.run_image_job(
                app.state.ollama_client,
                used_model,
                run_comfyui,
                comfyui_client=app.state.comfyui_client,
            )
        except VRAMBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ComfyUIConnectionError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"ComfyUI is not reachable at {app.state.settings.comfyui_url}: {exc}",
            ) from exc
        except ComfyUIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        progress.set_stage(progress_token, "saving")
        images_dir = Path(app.state.settings.images_dir)
        images_dir.mkdir(parents=True, exist_ok=True)
        filename = f"story_{story_id}_msg_{message_id}_{uuid.uuid4().hex[:8]}.png"
        (images_dir / filename).write_bytes(png_bytes)
        used_references = list(ip_adapter_result["used"])
        skipped_references = list(ip_adapter_result["skipped"])
        saved_references = ", ".join(used_references) if used_references else None
        try:
            saved_message = store.set_message_image(
                story_id,
                message_id,
                filename,
                image_prompt=positive_prompt,
                image_references=saved_references,
            )
        except (StoryNotFoundError, MessageNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "message": message_json(saved_message),
            "image_url": f"/api/images/{filename}",
            "positive_prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "reference_characters": used_references,
            "ip_adapter_used": bool(used_references),
            "ip_adapter_status": ip_adapter_result["status"],
            "skipped_reference_characters": skipped_references,
        }
    finally:
        progress.finish(progress_token)


@router.get("/api/images/{filename}")
def serve_image(http_request: Request, filename: str):
    if ".." in filename or not IMAGE_FILENAME.fullmatch(filename):
        raise HTTPException(status_code=400, detail="Invalid image filename")
    image_root = Path(http_request.app.state.settings.images_dir).resolve()
    image_path = (image_root / filename).resolve()
    if not image_path.is_relative_to(image_root):
        raise HTTPException(status_code=400, detail="Invalid image filename")
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(image_path, media_type="image/png")