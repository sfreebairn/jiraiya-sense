"""Dependency-free image upload validation and persistence helpers."""

from __future__ import annotations

import base64
import binascii
import os
import re
import subprocess
import tempfile
from pathlib import Path

from fastapi import HTTPException, Request

MAX_PORTRAIT_BYTES = 10 * 1024 * 1024
_DATA_URL_PREFIX = re.compile(r"^data:image/[A-Za-z0-9.+-]+;base64,", re.IGNORECASE)
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"


def _find_comfyui_python() -> Path | None:
    candidates: list[Path] = []
    comfy_path = os.environ.get("COMFYUI_PATH", "").strip()
    if comfy_path:
        candidates.append(Path(comfy_path) / "python_embeded" / "python.exe")
    user_profile = os.environ.get("USERPROFILE", "").strip()
    if user_profile:
        candidates.append(
            Path(user_profile) / "ComfyUI_windows_portable" / "python_embeded" / "python.exe"
        )
    candidates.extend(
        (
            Path.home() / "ComfyUI_windows_portable" / "python_embeded" / "python.exe",
            Path("ComfyUI_windows_portable") / "python_embeded" / "python.exe",
        )
    )
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _convert_to_png(image_bytes: bytes, suffix: str, fmt_label: str) -> bytes:
    comfy_python = _find_comfyui_python()
    if comfy_python is None:
        raise HTTPException(
            status_code=415,
            detail=f"{fmt_label} conversion is unavailable without ComfyUI's bundled Python; please upload a PNG image.",
        )
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / f"upload{suffix}"
        dst = Path(tmpdir) / "upload.png"
        src.write_bytes(image_bytes)
        try:
            subprocess.run(
                [
                    str(comfy_python),
                    "-c",
                    "import sys; from PIL import Image; "
                    "Image.open(sys.argv[1]).convert('RGB').save(sys.argv[2], 'PNG')",
                    str(src),
                    str(dst),
                ],
                check=True,
                timeout=30,
                capture_output=True,
            )
            return dst.read_bytes()
        except Exception as exc:
            raise HTTPException(
                status_code=415,
                detail=f"Could not convert {fmt_label} to PNG; please upload a PNG image.",
            ) from exc


def _validate_and_normalize_portrait(raw: bytes) -> bytes:
    if not raw:
        raise HTTPException(status_code=415, detail="Uploaded image body is empty")
    if len(raw) > MAX_PORTRAIT_BYTES:
        raise HTTPException(status_code=413, detail="Portrait image exceeds 10 MiB limit")
    if raw.startswith(_PNG_MAGIC):
        return raw
    if raw.startswith(_JPEG_MAGIC):
        return _convert_to_png(raw, ".jpg", "JPEG")
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return _convert_to_png(raw, ".webp", "WEBP")
    raise HTTPException(
        status_code=415,
        detail="Unsupported image format; please upload a PNG, JPEG, or WEBP image.",
    )


async def _read_portrait_upload(request: Request) -> bytes:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type == "application/json":
        body_bytes = await request.body()
        if not body_bytes:
            raise HTTPException(status_code=400, detail="Empty JSON body")
        if len(body_bytes) > MAX_PORTRAIT_BYTES:
            raise HTTPException(status_code=413, detail="Portrait upload exceeds 10 MiB limit")
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("image_base64"), str):
            raise HTTPException(
                status_code=400,
                detail="JSON body must include string 'image_base64'",
            )
        encoded = _DATA_URL_PREFIX.sub("", payload["image_base64"].strip())
        if not encoded:
            raise HTTPException(status_code=415, detail="Uploaded image data is empty")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 image data") from exc
        return _validate_and_normalize_portrait(raw)
    return _validate_and_normalize_portrait(await request.body())


def _save_portrait_bytes(images_dir: str | Path, filename: str, png_bytes: bytes) -> Path:
    root = Path(images_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / filename
    target.write_bytes(png_bytes)
    return target
