"""Direct image-engine diagnostics, independent of story data."""

from __future__ import annotations

import math
import secrets
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.images.comfyui import ComfyUIConnectionError, ComfyUIError
from app.images.uploads import _read_portrait_upload, _save_portrait_bytes
from app.images.vram import VRAMBusyError
from app.routes.images import (
    IMAGE_FILENAME,
    _flux_generate_options,
    _setting,
    _supports_keyword,
)

router = APIRouter()
MAX_LAB_REFERENCES = 4
_LAB_REFERENCE_PREFIX = "lab_ref_"


class ImageLabGenerateRequest(BaseModel):
    engine: str | None = None
    prompt: str
    negative_prompt: str = ""
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    cfg: float | None = None
    sampler: str | None = None
    scheduler: str | None = None
    seed: int | None = None
    reference_images: list[str] = Field(default_factory=list)
    reference_weight: float = 0.55


def _default_engine(settings) -> str:
    engine = (_setting(settings, "comfyui_engine", "sdxl") or "").strip().lower()
    return engine if engine in {"sdxl", "flux"} else "sdxl"


def _flux_options_and_defaults(settings, client) -> tuple[dict, int]:
    options = _flux_generate_options(settings, client)
    auto_steps = options.pop("_auto_hyper_steps", None)
    steps = auto_steps if auto_steps is not None else _setting(settings, "comfyui_flux_steps", 18)
    return options, steps


@router.get("/api/image-lab/engines")
def list_image_lab_engines(http_request: Request) -> dict:
    app = http_request.app
    settings = app.state.settings
    client = app.state.comfyui_client
    try:
        client.health()
        comfy_available = True
    except Exception:
        comfy_available = False

    try:
        checkpoints = client.list_checkpoints() if comfy_available else []
        sdxl_available = bool(checkpoints)
    except Exception:
        sdxl_available = False

    ip_check = getattr(client, "ip_adapter_available", None)
    try:
        supports_references = bool(ip_check()) if comfy_available and callable(ip_check) else False
    except Exception:
        supports_references = False

    try:
        flux_check = getattr(client, "flux_available", None)
        flux_unets_fn = getattr(client, "list_flux_unets", None)
        flux_available = bool(
            comfy_available
            and callable(flux_check)
            and flux_check()
            and callable(flux_unets_fn)
            and flux_unets_fn()
        )
    except Exception:
        flux_available = False

    flux_options, auto_steps = _flux_options_and_defaults(settings, client)
    sdxl_defaults = {
        "width": _setting(settings, "comfyui_width", 768),
        "height": _setting(settings, "comfyui_height", 768),
        "steps": _setting(settings, "comfyui_steps", 20),
        "cfg": _setting(settings, "comfyui_cfg", 7.0),
        "sampler": _setting(settings, "comfyui_sampler", "euler"),
        "scheduler": _setting(settings, "comfyui_scheduler", "normal"),
        "negative_prompt": "",
    }
    flux_defaults = {
        "width": _setting(settings, "comfyui_width", 768),
        "height": _setting(settings, "comfyui_height", 768),
        "steps": auto_steps,
        "cfg": flux_options.get("flux_guidance", 3.5),
        "sampler": "euler",
        "scheduler": "simple",
        "negative_prompt": "",
    }
    return {
        "engines": [
            {
                "id": "sdxl",
                "label": "SDXL",
                "available": sdxl_available,
                "supports_references": supports_references,
                "max_references": MAX_LAB_REFERENCES,
                "defaults": sdxl_defaults,
            },
            {
                "id": "flux",
                "label": "Flux.1",
                "available": flux_available,
                "supports_references": False,
                "max_references": 0,
                "defaults": flux_defaults,
            },
        ],
        "default_engine": _default_engine(settings),
    }


@router.post("/api/image-lab/references", status_code=status.HTTP_201_CREATED)
async def upload_image_lab_reference(http_request: Request) -> dict:
    png_bytes = await _read_portrait_upload(http_request)
    filename = f"lab_ref_{uuid.uuid4().hex}.png"
    _save_portrait_bytes(http_request.app.state.settings.images_dir, filename, png_bytes)
    return {"filename": filename, "url": f"/api/images/{filename}"}


def _validate_request(
    request: ImageLabGenerateRequest, settings, client, images_dir: Path
) -> dict:
    engine = (request.engine or _default_engine(settings)).strip().lower()
    if engine not in {"sdxl", "flux"}:
        raise HTTPException(status_code=422, detail="Unknown engine; expected sdxl or flux")
    prompt = request.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="Prompt must not be empty")
    if engine == "flux":
        flux_options, flux_steps = _flux_options_and_defaults(settings, client)
    else:
        flux_options = {}
        flux_steps = _setting(settings, "comfyui_flux_steps", 18)
    defaults = (
        {
            "width": _setting(settings, "comfyui_width", 768),
            "height": _setting(settings, "comfyui_height", 768),
            "steps": flux_steps,
            "cfg": _setting(settings, "comfyui_flux_guidance", 3.5),
            "sampler": "euler",
            "scheduler": "simple",
        }
        if engine == "flux"
        else {
            "width": _setting(settings, "comfyui_width", 768),
            "height": _setting(settings, "comfyui_height", 768),
            "steps": _setting(settings, "comfyui_steps", 20),
            "cfg": _setting(settings, "comfyui_cfg", 7.0),
            "sampler": _setting(settings, "comfyui_sampler", "euler"),
            "scheduler": _setting(settings, "comfyui_scheduler", "normal"),
        }
    )
    values = {
        name: getattr(request, name) if getattr(request, name) is not None else default
        for name, default in defaults.items()
    }
    for name in ("width", "height"):
        value = values[name]
        if value < 256 or value > 1536 or value % 8:
            raise HTTPException(
                status_code=422,
                detail=f"{name} must be a multiple of 8 between 256 and 1536",
            )
    if not 1 <= values["steps"] <= 100:
        raise HTTPException(status_code=422, detail="steps must be between 1 and 100")
    if not math.isfinite(values["cfg"]) or not 0 <= values["cfg"] <= 30:
        raise HTTPException(status_code=422, detail="cfg must be between 0 and 30")
    if request.seed is not None and not 0 <= request.seed <= 2**32 - 1:
        raise HTTPException(status_code=422, detail="seed must be between 0 and 2^32-1")
    if (
        not math.isfinite(request.reference_weight)
        or not 0 <= request.reference_weight <= 2
    ):
        raise HTTPException(
            status_code=422, detail="reference_weight must be between 0 and 2"
        )
    if len(request.reference_images) > MAX_LAB_REFERENCES:
        raise HTTPException(
            status_code=422,
            detail=f"At most {MAX_LAB_REFERENCES} reference images are allowed",
        )
    if request.reference_images and engine == "flux":
        raise HTTPException(
            status_code=422, detail="References are not supported for Flux"
        )
    safe_references: list[str] = []
    root = images_dir.resolve()
    for name in request.reference_images:
        if (
            not isinstance(name, str)
            or not name.startswith(_LAB_REFERENCE_PREFIX)
            or ".." in name
            or "/" in name
            or "\\" in name
            or not IMAGE_FILENAME.fullmatch(name)
        ):
            raise HTTPException(status_code=422, detail="Invalid reference image filename")
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(status_code=422, detail="Reference image does not exist")
        safe_references.append(name)
    return {
        "engine": engine,
        "prompt": prompt,
        "negative_prompt": request.negative_prompt,
        **values,
        "seed": request.seed if request.seed is not None else secrets.randbits(32),
        "reference_images": safe_references,
        "reference_weight": request.reference_weight,
        "_flux_options": flux_options,
    }


@router.post("/api/image-lab/generate")
def generate_image_lab_image(
    http_request: Request, request: ImageLabGenerateRequest
) -> dict:
    app = http_request.app
    settings = app.state.settings
    images_dir = Path(settings.images_dir)
    client = app.state.comfyui_client
    values = _validate_request(request, settings, client, images_dir)

    if values["reference_images"]:
        ip_check = getattr(client, "ip_adapter_available", None)
        try:
            available = bool(ip_check()) if callable(ip_check) else False
        except Exception:
            available = False
        if not available:
            raise HTTPException(
                status_code=409,
                detail="IP-Adapter is unavailable; install/load the IP-Adapter nodes and retry",
            )

    flux_options = values.pop("_flux_options")
    if values["engine"] == "flux":
        flux_options["flux_guidance"] = values["cfg"]
    seed = values["seed"]
    progress = app.state.image_progress
    progress_token = progress.begin(0, 0)
    if progress_token is None:
        raise HTTPException(status_code=409, detail="Another image generation job is already running")

    started_at = time.monotonic()
    try:
        def run_comfyui() -> bytes:
            progress.set_stage(progress_token, "rendering", total_steps=values["steps"])
            generate_image = client.generate_image
            options = {
                "checkpoint": _setting(settings, "comfyui_checkpoint", "") or None,
                "width": values["width"],
                "height": values["height"],
                "steps": values["steps"],
                "cfg": values["cfg"],
                "seed": seed,
                "sampler_name": values["sampler"],
                "scheduler": values["scheduler"],
            }
            if values["engine"] == "flux":
                options.update(flux_options)
                options["exact_sampling"] = True
            elif values["reference_images"]:
                upload_image = getattr(client, "upload_image", None)
                if not callable(upload_image):
                    raise HTTPException(
                        status_code=502, detail="ComfyUI image upload is unavailable"
                    )
                uploaded: list[str] = []
                for name in values["reference_images"]:
                    try:
                        uploaded.append(upload_image(images_dir / name))
                    except Exception as exc:
                        raise HTTPException(
                            status_code=502,
                            detail=f"IP-Adapter reference upload failed: {exc}",
                        ) from exc
                options.update(
                    reference_images=uploaded,
                    reference_mode="combined",
                    reference_weight=values["reference_weight"],
                )
            if _supports_keyword(generate_image, "progress_callback"):
                options["progress_callback"] = (
                    lambda step, total: progress.set_render_step(
                        progress_token, step, total
                    )
                )
            return generate_image(
                values["prompt"],
                values["negative_prompt"],
                **{
                    name: value
                    for name, value in options.items()
                    if _supports_keyword(generate_image, name)
                },
            )

        progress.set_stage(progress_token, "unloading")
        try:
            png_bytes = app.state.vram_manager.run_image_job(
                app.state.ollama_client,
                None,
                run_comfyui,
                comfyui_client=client,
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

        progress.set_stage(progress_token, "saving")
        images_dir.mkdir(parents=True, exist_ok=True)
        filename = f"lab_{uuid.uuid4().hex}.png"
        (images_dir / filename).write_bytes(png_bytes)
        elapsed_seconds = time.monotonic() - started_at
        run = app.state.story_store.create_image_lab_run(
            filename=filename,
            engine=values["engine"],
            prompt=values["prompt"],
            negative_prompt=values["negative_prompt"],
            width=values["width"],
            height=values["height"],
            steps=values["steps"],
            cfg=values["cfg"],
            sampler=values["sampler"],
            scheduler=values["scheduler"],
            seed=seed,
            reference_images=values["reference_images"],
            reference_weight=values["reference_weight"],
            elapsed_seconds=elapsed_seconds,
        )
        return run
    finally:
        progress.finish(progress_token)


@router.get("/api/image-lab/history")
def list_image_lab_history(http_request: Request) -> dict:
    return {"runs": http_request.app.state.story_store.list_image_lab_runs(50)}


@router.delete("/api/image-lab/history/{run_id}")
def delete_image_lab_history_run(http_request: Request, run_id: int) -> dict:
    if not http_request.app.state.story_store.delete_image_lab_run(run_id):
        raise HTTPException(status_code=404, detail=f"Image Lab run {run_id} not found")
    return {"deleted": True}
