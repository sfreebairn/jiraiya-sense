"""HTTP adapter for the local ComfyUI prompt API."""

from __future__ import annotations

import logging
from pathlib import Path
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
        generation_timeout: float = 900.0,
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

    def ip_adapter_available(self) -> bool:
        """Return True only when ComfyUI_IPAdapter_plus nodes are loaded."""
        try:
            data = self._json("GET", "/object_info")
        except Exception as exc:
            logger.debug("IP-Adapter availability check failed: %s", exc)
            return False
        return "IPAdapterUnifiedLoader" in data and "IPAdapterAdvanced" in data

    def list_flux_unets(self) -> list[str]:
        """Return installed GGUF UNet names from ComfyUI-GGUF's UnetLoaderGGUF."""
        try:
            data = self._json("GET", "/object_info/UnetLoaderGGUF")
        except Exception as exc:
            logger.debug("Flux UNet listing failed: %s", exc)
            return []
        loader = data.get("UnetLoaderGGUF")
        required = loader.get("input", {}).get("required", {}) if isinstance(loader, dict) else {}
        choices = required.get("unet_name") if isinstance(required, dict) else None
        if isinstance(choices, list) and choices:
            unets = choices[0]
            if isinstance(unets, list):
                return [name for name in unets if isinstance(name, str)]
        return []

    def list_loras(self) -> list[str]:
        """Return installed LoRA filenames from ComfyUI's LoraLoaderModelOnly."""
        try:
            data = self._json("GET", "/object_info/LoraLoaderModelOnly")
        except Exception as exc:
            logger.debug("LoRA listing failed: %s", exc)
            return []
        loader = data.get("LoraLoaderModelOnly")
        required = loader.get("input", {}).get("required", {}) if isinstance(loader, dict) else {}
        choices = required.get("lora_name") if isinstance(required, dict) else None
        if isinstance(choices, list) and choices:
            loras = choices[0]
            if isinstance(loras, list):
                return [name for name in loras if isinstance(name, str)]
        return []

    def flux_available(self) -> bool:
        """Return True when ComfyUI-GGUF and FluxGuidance nodes are loaded."""
        try:
            data = self._json("GET", "/object_info")
        except Exception as exc:
            logger.debug("Flux availability check failed: %s", exc)
            return False
        return (
            "UnetLoaderGGUF" in data
            and "DualCLIPLoaderGGUF" in data
            and "FluxGuidance" in data
        )

    def upload_image(self, path: str | Path) -> str:
        """Upload a local image to ComfyUI's input directory and return its name."""
        file_path = Path(path)
        suffix = file_path.suffix.lower()
        content_type = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }.get(suffix, "application/octet-stream")
        image_bytes = file_path.read_bytes()
        data = self._json(
            "POST",
            "/upload/image",
            files={"image": (file_path.name, image_bytes, content_type)},
            data={"overwrite": "true"},
        )
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ComfyUIError("ComfyUI upload response is missing image name")
        subfolder = data.get("subfolder")
        if isinstance(subfolder, str) and subfolder.strip("/\\"):
            return f"{subfolder.strip('/\\')}/{name}"
        return name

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

    @staticmethod
    def build_ipadapter_workflow(
        positive_prompt: str,
        negative_prompt: str,
        checkpoint: str,
        reference_images: list[str],
        width: int = 768,
        height: int = 768,
        steps: int = 20,
        cfg: float = 7.0,
        seed: int | None = None,
        sampler_name: str = "euler",
        scheduler: str = "normal",
    ) -> dict:
        """Build a txt2img workflow chained through IP-Adapter reference nodes."""
        workflow = ComfyUIClient.build_txt2img_workflow(
            positive_prompt,
            negative_prompt,
            checkpoint,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            sampler_name=sampler_name,
            scheduler=scheduler,
        )
        if not reference_images:
            return workflow

        workflow["10"] = {
            "class_type": "IPAdapterUnifiedLoader",
            "inputs": {
                "model": ["1", 0],
                "preset": "PLUS (high strength)",
            },
        }
        ref_count = len(reference_images)
        if ref_count > 1:
            workflow["100"] = {
                "class_type": "SolidMask",
                "inputs": {"value": 0.0, "width": width, "height": height},
            }
            slice_width = max(1, width // ref_count)
            feather_px = max(8, min(64, slice_width // 6))

        prev_model = ["10", 0]
        for index, ref_name in enumerate(reference_images, start=1):
            load_id = str(10 + index * 2 - 1)
            apply_id = str(10 + index * 2)
            workflow[load_id] = {
                "class_type": "LoadImage",
                "inputs": {"image": ref_name},
            }
            apply_inputs = {
                "model": prev_model,
                "ipadapter": ["10", 1],
                "image": [load_id, 0],
                "weight": 0.55,
                "weight_type": "linear",
                "combine_embeds": "concat",
                "start_at": 0.15,
                "end_at": 0.85,
                "embeds_scaling": "V only",
            }
            if ref_count > 1:
                slot = index - 1
                slice_x = slot * slice_width
                region_w = width - slice_x if index == ref_count else slice_width
                mask_base = 100 + index * 3
                solid_id = str(mask_base - 2)
                feather_id = str(mask_base - 1)
                composite_id = str(mask_base)
                workflow[solid_id] = {
                    "class_type": "SolidMask",
                    "inputs": {"value": 1.0, "width": region_w, "height": height},
                }
                workflow[feather_id] = {
                    "class_type": "FeatherMask",
                    "inputs": {
                        "mask": [solid_id, 0],
                        "left": feather_px if slot > 0 else 0,
                        "top": 0,
                        "right": feather_px if index < ref_count else 0,
                        "bottom": 0,
                    },
                }
                workflow[composite_id] = {
                    "class_type": "MaskComposite",
                    "inputs": {
                        "destination": ["100", 0],
                        "source": [feather_id, 0],
                        "x": slice_x,
                        "y": 0,
                        "operation": "add",
                    },
                }
                apply_inputs["attn_mask"] = [composite_id, 0]
            workflow[apply_id] = {
                "class_type": "IPAdapterAdvanced",
                "inputs": apply_inputs,
            }
            prev_model = [apply_id, 0]
        workflow["5"]["inputs"]["model"] = prev_model
        return workflow

    @staticmethod
    def build_lab_reference_workflow(
        positive_prompt: str,
        negative_prompt: str,
        checkpoint: str,
        reference_images: list[str],
        width: int = 768,
        height: int = 768,
        steps: int = 20,
        cfg: float = 7.0,
        seed: int | None = None,
        sampler_name: str = "euler",
        scheduler: str = "normal",
        reference_weight: float = 0.55,
    ) -> dict:
        """Build a single unmasked IP-Adapter graph for an Image Lab reference set."""
        workflow = ComfyUIClient.build_txt2img_workflow(
            positive_prompt,
            negative_prompt,
            checkpoint,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            sampler_name=sampler_name,
            scheduler=scheduler,
        )
        if not reference_images:
            return workflow
        workflow["10"] = {
            "class_type": "IPAdapterUnifiedLoader",
            "inputs": {
                "model": ["1", 0],
                "preset": "PLUS (high strength)",
            },
        }
        for index, name in enumerate(reference_images):
            workflow[str(11 + index)] = {
                "class_type": "LoadImage",
                "inputs": {"image": name},
            }
        image_output = [str(11), 0]
        for index in range(1, len(reference_images)):
            batch_id = str(20 + index)
            workflow[batch_id] = {
                "class_type": "ImageBatch",
                "inputs": {
                    "image1": image_output,
                    "image2": [str(11 + index), 0],
                },
            }
            image_output = [batch_id, 0]
        workflow["30"] = {
            "class_type": "IPAdapterAdvanced",
            "inputs": {
                "model": ["10", 0],
                "ipadapter": ["10", 1],
                "image": image_output,
                "weight": reference_weight,
                "weight_type": "linear",
                "combine_embeds": "concat",
                "start_at": 0.15,
                "end_at": 0.85,
                "embeds_scaling": "V only",
            },
        }
        workflow["5"]["inputs"]["model"] = ["30", 0]
        return workflow

    @staticmethod
    def build_flux_workflow(
        positive_prompt: str,
        *,
        unet_name: str,
        clip_t5: str = "t5-v1_1-xxl-encoder-Q4_K_M.gguf",
        clip_l: str = "clip_l.safetensors",
        vae_name: str = "ae.safetensors",
        width: int = 768,
        height: int = 768,
        steps: int = 20,
        guidance: float = 3.5,
        seed: int | None = None,
        sampler_name: str = "euler",
        scheduler: str = "simple",
        lora_name: str | None = None,
        lora_strength: float = 0.85,
    ) -> dict:
        """Build a Flux.1 GGUF txt2img workflow for ComfyUI-GGUF."""
        seed = random.randint(0, 2**32 - 1) if seed is None else seed
        workflow: dict[str, dict] = {
            "1": {
                "class_type": "UnetLoaderGGUF",
                "inputs": {"unet_name": unet_name},
            },
            "2": {
                "class_type": "DualCLIPLoaderGGUF",
                "inputs": {
                    "clip_name1": clip_t5,
                    "clip_name2": clip_l,
                    "type": "flux",
                },
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": vae_name},
            },
            "4": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": positive_prompt, "clip": ["2", 0]},
            },
            "5": {
                "class_type": "FluxGuidance",
                "inputs": {"conditioning": ["4", 0], "guidance": float(guidance)},
            },
            "6": {
                "class_type": "ConditioningZeroOut",
                "inputs": {"conditioning": ["4", 0]},
            },
            "7": {
                "class_type": "EmptySD3LatentImage",
                "inputs": {"width": width, "height": height, "batch_size": 1},
            },
            "8": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed,
                    "steps": steps,
                    "cfg": 1.0,
                    "sampler_name": sampler_name,
                    "scheduler": scheduler,
                    "denoise": 1,
                    "model": ["1", 0],
                    "positive": ["5", 0],
                    "negative": ["6", 0],
                    "latent_image": ["7", 0],
                },
            },
            "9": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["8", 0], "vae": ["3", 0]},
            },
            "10": {
                "class_type": "SaveImage",
                "inputs": {"images": ["9", 0], "filename_prefix": "jiraiya_sense"},
            },
        }
        cleaned_lora = (lora_name or "").strip()
        if cleaned_lora:
            workflow["11"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["1", 0],
                    "lora_name": cleaned_lora,
                    "strength_model": float(lora_strength),
                },
            }
            workflow["8"]["inputs"]["model"] = ["11", 0]
        return workflow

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
        reference_images: list[str] | None = None,
        reference_mode: str | None = None,
        reference_weight: float = 0.55,
        engine: str = "sdxl",
        exact_sampling: bool = False,
        flux_unet: str | None = None,
        flux_clip_t5: str = "t5-v1_1-xxl-encoder-Q4_K_M.gguf",
        flux_clip_l: str = "clip_l.safetensors",
        flux_vae: str = "ae.safetensors",
        flux_guidance: float = 3.5,
        flux_lora: str | None = None,
        flux_lora_strength: float = 0.85,
    ) -> bytes:
        normalized_engine = (engine or "sdxl").strip().lower()
        if normalized_engine == "flux":
            resolved_unet = (flux_unet or "").strip()
            if not resolved_unet:
                unets = self.list_flux_unets()
                resolved_unet = unets[0] if unets else ""
            if not resolved_unet:
                raise ComfyUIError(
                    "No Flux GGUF UNet model is installed in ComfyUI/models/unet/"
                )
            # When switching to Flux mid-session from an SDXL server launch,
            # SDXL's dpmpp_2m_sde/karras defaults hurt Flux quality; fall back
            # to Flux's standard euler/simple pair.
            if exact_sampling:
                flux_sampler = sampler_name
                flux_scheduler = scheduler
            else:
                flux_sampler = sampler_name or "euler"
                flux_scheduler = scheduler or "simple"
                flux_sampler = (
                    "euler"
                    if flux_sampler in {"dpmpp_2m_sde", "dpmpp_2m"}
                    else flux_sampler
                )
                flux_scheduler = (
                    "simple"
                    if flux_scheduler in {"normal", "karras"}
                    else flux_scheduler
                )
            workflow = self.build_flux_workflow(
                positive_prompt,
                unet_name=resolved_unet,
                clip_t5=flux_clip_t5,
                clip_l=flux_clip_l,
                vae_name=flux_vae,
                width=width,
                height=height,
                steps=steps,
                guidance=flux_guidance,
                seed=seed,
                sampler_name=flux_sampler,
                scheduler=flux_scheduler,
                lora_name=flux_lora,
                lora_strength=flux_lora_strength,
            )
        else:
            resolved_checkpoint = checkpoint.strip() if checkpoint else ""
            if not resolved_checkpoint:
                checkpoints = self.list_checkpoints()
                resolved_checkpoint = checkpoints[0] if checkpoints else ""
            if not resolved_checkpoint:
                raise ComfyUIError("No ComfyUI checkpoint is installed")

            if reference_images and reference_mode == "combined":
                workflow = self.build_lab_reference_workflow(
                    positive_prompt,
                    negative_prompt,
                    resolved_checkpoint,
                    list(reference_images),
                    width=width,
                    height=height,
                    steps=steps,
                    cfg=cfg,
                    seed=seed,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                    reference_weight=reference_weight,
                )
            elif reference_images:
                workflow = self.build_ipadapter_workflow(
                    positive_prompt,
                    negative_prompt,
                    resolved_checkpoint,
                    list(reference_images),
                    width=width,
                    height=height,
                    steps=steps,
                    cfg=cfg,
                    seed=seed,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                )
            else:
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
        last_progress_at = [0.0]
        if progress_callback is not None and self.transport is None:
            client_id = uuid.uuid4().hex

            def on_progress(step: int, total: int, prompt_id: str | None) -> None:
                last_progress_at[0] = time.monotonic()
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
                if last_progress_at[0] > 0.0:
                    deadline = max(
                        deadline,
                        last_progress_at[0] + min(self.generation_timeout, 180.0),
                    )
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
                    self._cancel_prompt(prompt_id)
                    raise ComfyUIError("ComfyUI image generation timed out")
                time.sleep(min(self.poll_interval, remaining))
        finally:
            if listener is not None:
                listener.stop()

    def _cancel_prompt(self, prompt_id: str) -> None:
        """Best-effort removal/interrupt of a timed-out ComfyUI job so the queue stays clear."""
        try:
            with httpx.Client(timeout=5.0, transport=self.transport) as client:
                client.post(f"{self.base_url}/queue", json={"delete": [prompt_id]})
                client.post(f"{self.base_url}/interrupt")
        except Exception as exc:
            logger.debug("ComfyUI timeout cancel skipped: %s", exc)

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

