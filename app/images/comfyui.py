"""HTTP adapter for the local ComfyUI prompt API."""

from __future__ import annotations

import logging
import random
import time
import uuid

import httpx

from app.images.comfy_ws import ComfyProgressListener

logger = logging.getLogger(__name__)


class ComfyUIError(Exception):
    """ComfyUI rejected a request or failed to produce an image."""


class ComfyUIConnectionError(ComfyUIError):
    """ComfyUI could not be reached."""


class ComfyUIClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = 300.0,
        transport: httpx.BaseTransport | None = None,
        poll_interval: float = 0.5,
        generation_timeout: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.transport = transport
        self.poll_interval = poll_interval
        self.generation_timeout = generation_timeout

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                response = client.request(method, f"{self.base_url}{path}", **kwargs)
        except httpx.RequestError as exc:
            raise ComfyUIConnectionError(str(exc) or "Could not connect to ComfyUI") from exc
        if not 200 <= response.status_code < 300:
            raise ComfyUIError(
                f"ComfyUI returned HTTP {response.status_code}: {response.text[:500]}"
            )
        return response

    def _json(self, method: str, path: str, **kwargs) -> dict:
        response = self._request(method, path, **kwargs)
        try:
            data = response.json()
        except (ValueError, TypeError) as exc:
            raise ComfyUIError("ComfyUI returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise ComfyUIError("ComfyUI returned an unexpected response")
        return data

    def health(self) -> dict:
        return self._json("GET", "/system_stats")

    def list_checkpoints(self) -> list[str]:
        data = self._json("GET", "/object_info/CheckpointLoaderSimple")
        loader = data.get("CheckpointLoaderSimple")
        required = loader.get("input", {}).get("required", {}) if isinstance(loader, dict) else {}
        choices = required.get("ckpt_name") if isinstance(required, dict) else None
        if isinstance(choices, list) and choices:
            checkpoints = choices[0]
            if isinstance(checkpoints, list):
                return [name for name in checkpoints if isinstance(name, str)]
        return []

    @staticmethod
    def build_txt2img_workflow(
        positive_prompt: str,
        negative_prompt: str,
        checkpoint: str,
        width: int = 768,
        height: int = 768,
        steps: int = 20,
        cfg: float = 7.0,
        seed: int | None = None,
        sampler_name: str = "euler",
        scheduler: str = "normal",
    ) -> dict:
        seed = random.randint(0, 2**32 - 1) if seed is None else seed
        return {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": positive_prompt, "clip": ["1", 1]}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["1", 1]}},
            "4": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
            "5": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed,
                    "steps": steps,
                    "cfg": cfg,
                    "sampler_name": sampler_name or "euler",
                    "scheduler": scheduler or "normal",
                    "denoise": 1,
                    "model": ["1", 0],
                    "positive": ["2", 0],
                    "negative": ["3", 0],
                    "latent_image": ["4", 0],
                },
            },
            "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
            "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "jiraiya_sense"}},
        }

    def generate_image(
        self,
        positive_prompt: str,
        negative_prompt: str,
        checkpoint: str | None = None,
        width: int = 768,
        height: int = 768,
        steps: int = 20,
        cfg: float = 7.0,
        seed: int | None = None,
        sampler_name: str = "euler",
        scheduler: str = "normal",
        progress_callback=None,
    ) -> bytes:
        resolved_checkpoint = checkpoint.strip() if checkpoint else ""
        if not resolved_checkpoint:
            checkpoints = self.list_checkpoints()
            resolved_checkpoint = checkpoints[0] if checkpoints else ""
        if not resolved_checkpoint:
            raise ComfyUIError("No ComfyUI checkpoint is installed")

        workflow = self.build_txt2img_workflow(
            positive_prompt,
            negative_prompt,
            resolved_checkpoint,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            sampler_name=sampler_name,
            scheduler=scheduler,
        )
        listener = None
        prompt_request = {"prompt": workflow}
        if progress_callback is not None and self.transport is None:
            client_id = uuid.uuid4().hex

            def on_progress(step: int, total: int, prompt_id: str | None) -> None:
                progress_callback(step, total)

            listener = ComfyProgressListener(self.base_url, client_id, on_progress)
            listener.start()
            prompt_request["client_id"] = client_id

        try:
            submitted = self._json("POST", "/prompt", json=prompt_request)
            prompt_id = submitted.get("prompt_id")
            if not isinstance(prompt_id, str) or not prompt_id:
                details = submitted.get("error") or submitted.get("node_errors") or "missing prompt_id"
                raise ComfyUIError(f"ComfyUI rejected the workflow: {details}")

            deadline = time.monotonic() + self.generation_timeout
            while True:
                history = self._json("GET", f"/history/{prompt_id}")
                entry = history.get(prompt_id)
                if isinstance(entry, dict):
                    status = entry.get("status")
                    if isinstance(status, dict) and status.get("status_str") == "error":
                        raise ComfyUIError(f"ComfyUI image generation failed: {status}")
                    outputs = entry.get("outputs")
                    if isinstance(outputs, dict):
                        for output in outputs.values():
                            images = output.get("images") if isinstance(output, dict) else None
                            if isinstance(images, list) and images:
                                image = images[0]
                                if isinstance(image, dict) and image.get("filename"):
                                    response = self._request(
                                        "GET",
                                        "/view",
                                        params={
                                            "filename": image["filename"],
                                            "subfolder": image.get("subfolder", ""),
                                            "type": image.get("type", "output"),
                                        },
                                    )
                                    return response.content
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ComfyUIError("ComfyUI image generation timed out")
                time.sleep(min(self.poll_interval, remaining))
        finally:
            if listener is not None:
                listener.stop()

    def free_memory(self) -> bool:
        """Ask ComfyUI to unload its models and free VRAM (POST /free).

        Best effort: returns True when ComfyUI accepted the request and False
        (after logging) when ComfyUI is stopped, unreachable, or errors, so
        callers such as chat never fail because of this cleanup.
        """
        try:
            with httpx.Client(timeout=10.0, transport=self.transport) as client:
                response = client.post(
                    f"{self.base_url}/free",
                    json={"unload_models": True, "free_memory": True},
                )
        except Exception as exc:  # ComfyUI not running, timeouts, etc.
            logger.info("ComfyUI memory release skipped: %s", exc)
            return False
        if not 200 <= response.status_code < 300:
            logger.info(
                "ComfyUI memory release skipped: HTTP %s", response.status_code
            )
            return False
        return True

