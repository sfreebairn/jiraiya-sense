"""TDD tests for Flux.1 GGUF image generation engine (Spec 15)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import prompts
from app.config import Settings, load_settings
from app.images.comfyui import ComfyUIClient
from app.main import create_app
from app.storage.sqlite import StoryStore

REPO_ROOT = Path(__file__).resolve().parent.parent


class FluxConfigTests(unittest.TestCase):
    def test_defaults_keep_sdxl_and_set_flux_defaults(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = load_settings()
        self.assertEqual(settings.comfyui_engine, "sdxl")
        self.assertEqual(settings.comfyui_flux_unet, "")
        self.assertEqual(settings.comfyui_flux_clip_t5, "t5-v1_1-xxl-encoder-Q4_K_M.gguf")
        self.assertEqual(settings.comfyui_flux_clip_l, "clip_l.safetensors")
        self.assertEqual(settings.comfyui_flux_vae, "ae.safetensors")
        self.assertAlmostEqual(settings.comfyui_flux_guidance, 3.5)
        self.assertEqual(settings.comfyui_flux_lora, "")
        self.assertAlmostEqual(settings.comfyui_flux_lora_strength, 0.85)
        self.assertEqual(settings.comfyui_flux_steps, 18)
        self.assertAlmostEqual(settings.comfyui_timeout, 900.0)

    def test_env_overrides_enable_flux_engine(self) -> None:
        env = {
            "COMFYUI_ENGINE": "FLUX",
            "COMFYUI_FLUX_UNET": "flux1-dev-Q4_K_S.gguf",
            "COMFYUI_FLUX_CLIP_T5": "t5-custom.gguf",
            "COMFYUI_FLUX_CLIP_L": "clip_l_custom.safetensors",
            "COMFYUI_FLUX_VAE": "ae_custom.safetensors",
            "COMFYUI_FLUX_GUIDANCE": "4.0",
            "COMFYUI_FLUX_LORA": "detail.safetensors",
            "COMFYUI_FLUX_LORA_STRENGTH": "0.75",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = load_settings()
        self.assertEqual(settings.comfyui_engine, "flux")
        self.assertEqual(settings.comfyui_flux_unet, "flux1-dev-Q4_K_S.gguf")
        self.assertEqual(settings.comfyui_flux_clip_t5, "t5-custom.gguf")
        self.assertEqual(settings.comfyui_flux_clip_l, "clip_l_custom.safetensors")
        self.assertEqual(settings.comfyui_flux_vae, "ae_custom.safetensors")
        self.assertAlmostEqual(settings.comfyui_flux_guidance, 4.0)
        self.assertEqual(settings.comfyui_flux_lora, "detail.safetensors")
        self.assertAlmostEqual(settings.comfyui_flux_lora_strength, 0.75)


class FluxWorkflowTests(unittest.TestCase):
    def test_build_flux_workflow_has_gguf_dual_clip_guidance_and_cfg_one(self) -> None:
        workflow = ComfyUIClient.build_flux_workflow(
            "A photorealistic medium wide shot of two travelers standing by a lantern-lit pier.",
            unet_name="flux1-dev-Q4_K_S.gguf",
            clip_t5="t5-v1_1-xxl-encoder-Q4_K_M.gguf",
            clip_l="clip_l.safetensors",
            vae_name="ae.safetensors",
            width=768,
            height=768,
            steps=20,
            guidance=3.5,
            seed=42,
        )
        by_type = {node["class_type"]: node for node in workflow.values()}
        self.assertIn("UnetLoaderGGUF", by_type)
        self.assertEqual(by_type["UnetLoaderGGUF"]["inputs"]["unet_name"], "flux1-dev-Q4_K_S.gguf")
        self.assertIn("DualCLIPLoaderGGUF", by_type)
        self.assertEqual(by_type["DualCLIPLoaderGGUF"]["inputs"]["type"], "flux")
        self.assertEqual(
            by_type["DualCLIPLoaderGGUF"]["inputs"]["clip_name1"],
            "t5-v1_1-xxl-encoder-Q4_K_M.gguf",
        )
        self.assertEqual(
            by_type["DualCLIPLoaderGGUF"]["inputs"]["clip_name2"],
            "clip_l.safetensors",
        )
        self.assertIn("VAELoader", by_type)
        self.assertEqual(by_type["VAELoader"]["inputs"]["vae_name"], "ae.safetensors")
        self.assertIn("FluxGuidance", by_type)
        self.assertAlmostEqual(by_type["FluxGuidance"]["inputs"]["guidance"], 3.5)
        self.assertIn("ConditioningZeroOut", by_type)
        self.assertIn("EmptySD3LatentImage", by_type)
        self.assertIn("KSampler", by_type)
        self.assertAlmostEqual(by_type["KSampler"]["inputs"]["cfg"], 1.0)
        self.assertEqual(by_type["KSampler"]["inputs"]["scheduler"], "simple")
        self.assertNotIn("LoraLoaderModelOnly", by_type)

    def test_build_flux_workflow_inserts_optional_lora_node(self) -> None:
        workflow = ComfyUIClient.build_flux_workflow(
            "A portrait of a wizard in a candlelit library.",
            unet_name="flux1-dev-Q4_K_S.gguf",
            lora_name="realism.safetensors",
            lora_strength=0.8,
            seed=7,
        )
        by_type = {node["class_type"]: node for node in workflow.values()}
        self.assertIn("LoraLoaderModelOnly", by_type)
        self.assertEqual(by_type["LoraLoaderModelOnly"]["inputs"]["lora_name"], "realism.safetensors")
        self.assertAlmostEqual(by_type["LoraLoaderModelOnly"]["inputs"]["strength_model"], 0.8)
        lora_id = next(nid for nid, node in workflow.items() if node["class_type"] == "LoraLoaderModelOnly")
        self.assertEqual(by_type["KSampler"]["inputs"]["model"], [lora_id, 0])


class FluxPromptBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = StoryStore(Path(self.tmp.name) / "test.db")
        self.story = self.store.create_story(
            "Harbour Dusk",
            setup_prompt="A foggy harbour town at dusk.",
            style="photorealistic",
        )
        self.store.add_character(
            self.story.id,
            "Elara",
            notes="A guide at the docks",
            appearance="silver hair, dark blue cloak",
        )
        self.msg = self.store.append_message(
            self.story.id,
            "assistant",
            "Elara leans over the wooden rail, holding a brass lantern up toward the mist.",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_flux_scene_prompt_asks_for_natural_language_sentences(self) -> None:
        msgs = prompts.build_scene_image_prompt_messages(
            self.story,
            self.store.list_characters(self.story.id),
            [self.msg],
            self.msg,
            engine="flux",
        )
        system = msgs[0]["content"].lower()
        self.assertIn("flux", system)
        self.assertIn("natural", system)
        self.assertNotIn("comma-separated list", system)

    def test_flux_finalize_allows_richer_prompt_beyond_60_words(self) -> None:
        long_prompt = " ".join(["photorealistic"] + [f"detail{i}" for i in range(90)])
        sdxl_final = prompts.finalize_scene_prompt(
            long_prompt,
            self.story,
            [],
            self.msg,
            from_model=True,
            engine="sdxl",
        )
        flux_final = prompts.finalize_scene_prompt(
            long_prompt,
            self.story,
            [],
            self.msg,
            from_model=True,
            engine="flux",
        )
        self.assertLessEqual(len(sdxl_final.split()), prompts.MAX_SCENE_PROMPT_WORDS)
        self.assertGreater(len(flux_final.split()), prompts.MAX_SCENE_PROMPT_WORDS)


class FluxRouteIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = StoryStore(self.root / "test.db")
        self.settings = Settings(
            db_path=str(self.root / "test.db"),
            images_dir=str(self.root / "images"),
            ollama_model="test-model",
            comfyui_engine="flux",
            comfyui_flux_unet="flux1-dev-Q4_K_S.gguf",
            comfyui_flux_lora="style.safetensors",
            comfyui_flux_lora_strength=0.9,
        )

        class FakeOllama:
            def __init__(self) -> None:
                self.chat_calls = []

            def list_models(self):
                return ["test-model"]

            def chat(self, model, messages, **kwargs):
                self.chat_calls.append({"model": model, "messages": messages, **kwargs})
                return json.dumps(
                    {
                        "positive_prompt": "A photorealistic medium wide shot of Elara lifting a glowing brass lantern on a foggy wooden pier at dusk.",
                        "negative_prompt": "",
                        "visible_characters": ["Elara"],
                    }
                )

            def unload_model(self, model):
                return True

        class FakeComfy:
            def __init__(self) -> None:
                self.generate_calls = []

            def health(self):
                return {"system": {}}

            def list_checkpoints(self):
                return ["sdxl.safetensors"]

            def list_flux_unets(self):
                return ["flux1-dev-Q4_K_S.gguf"]

            def flux_available(self):
                return True

            def ip_adapter_available(self):
                return True

            def generate_image(self, positive_prompt, negative_prompt, **kwargs):
                self.generate_calls.append(
                    {
                        "positive_prompt": positive_prompt,
                        "negative_prompt": negative_prompt,
                        **kwargs,
                    }
                )
                return b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

            def free_memory(self):
                return True

        self.ollama = FakeOllama()
        self.comfy = FakeComfy()
        self.app = create_app(
            settings=self.settings,
            ollama_client=self.ollama,
            story_store=self.store,
            comfyui_client=self.comfy,
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_image_health_reports_flux_engine_and_unets(self) -> None:
        resp = self.client.get("/api/images/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["engine"], "flux")
        self.assertTrue(data["flux_available"])
        self.assertEqual(data["flux_unets"], ["flux1-dev-Q4_K_S.gguf"])
        self.assertEqual(data["selected_flux_unet"], "flux1-dev-Q4_K_S.gguf")

    def test_scene_image_route_passes_flux_engine_options_and_skips_sdxl_ip_adapter(self) -> None:
        story = self.store.create_story("Flux Story", style="photorealistic")
        images_dir = Path(self.settings.images_dir)
        images_dir.mkdir(parents=True, exist_ok=True)
        (images_dir / "elara_ref.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
        self.store.add_character(
            story.id,
            "Elara",
            appearance="silver hair",
            reference_image_path="elara_ref.png",
        )
        msg = self.store.append_message(story.id, "assistant", "Elara smiles in the lantern light.")

        resp = self.client.post(f"/api/stories/{story.id}/messages/{msg.id}/image")
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["ip_adapter_status"], "unsupported_engine")
        self.assertEqual(len(self.comfy.generate_calls), 1)
        call = self.comfy.generate_calls[0]
        self.assertEqual(call["engine"], "flux")
        self.assertEqual(call["flux_unet"], "flux1-dev-Q4_K_S.gguf")
        self.assertEqual(call["flux_lora"], "style.safetensors")
        self.assertAlmostEqual(call["flux_lora_strength"], 0.9)
        self.assertEqual(call["steps"], 18)
        self.assertNotIn("reference_images", call)

    def test_portrait_route_passes_flux_engine_options(self) -> None:
        story = self.store.create_story("Flux Portrait", style="photorealistic")
        char = self.store.add_character(story.id, "Elara", appearance="silver hair, blue cloak")
        resp = self.client.post(f"/api/stories/{story.id}/characters/{char.id}/portrait")
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(len(self.comfy.generate_calls), 1)
        self.assertEqual(self.comfy.generate_calls[0]["engine"], "flux")
        self.assertEqual(self.comfy.generate_calls[0]["flux_unet"], "flux1-dev-Q4_K_S.gguf")

    def test_start_script_exposes_image_engine_parameter(self) -> None:
        script = (REPO_ROOT / "scripts" / "start.ps1").read_text(encoding="utf-8")
        self.assertIn("$ImageEngine", script)
        self.assertIn("COMFYUI_ENGINE", script)

    def test_per_story_image_engine_overrides_server_default_in_routes(self) -> None:
        # Server default is flux in this fixture; override one story to sdxl.
        create_resp = self.client.post(
            "/api/stories",
            json={"title": "SDXL Override", "image_engine": "sdxl"},
        )
        self.assertEqual(create_resp.status_code, 201, create_resp.text)
        story_data = create_resp.json()["story"]
        self.assertEqual(story_data["image_engine"], "sdxl")
        story_id = story_data["id"]

        msg = self.store.append_message(story_id, "assistant", "Sunlight hits the courtyard.")
        img_resp = self.client.post(f"/api/stories/{story_id}/messages/{msg.id}/image")
        self.assertEqual(img_resp.status_code, 200, img_resp.text)
        self.assertEqual(len(self.comfy.generate_calls), 1)
        self.assertNotIn("engine", self.comfy.generate_calls[0])

        # Switch the same story to flux via PATCH and confirm Flux is used next.
        patch_resp = self.client.patch(
            f"/api/stories/{story_id}",
            json={"image_engine": "flux"},
        )
        self.assertEqual(patch_resp.status_code, 200, patch_resp.text)
        self.assertEqual(patch_resp.json()["story"]["image_engine"], "flux")

        img_resp2 = self.client.post(f"/api/stories/{story_id}/messages/{msg.id}/image")
        self.assertEqual(img_resp2.status_code, 200, img_resp2.text)
        self.assertEqual(self.comfy.generate_calls[-1]["engine"], "flux")

        # Reject invalid image_engine values cleanly.
        bad_resp = self.client.patch(
            f"/api/stories/{story_id}",
            json={"image_engine": "invalid_engine"},
        )
        self.assertEqual(bad_resp.status_code, 400)

    def test_flux_generate_uses_flux_safe_sampler_even_when_sdxl_defaults_passed(self) -> None:
        captured: list[dict] = []

        class RecordingClient(ComfyUIClient):
            def _json(self, method: str, path: str, **kwargs):
                if path == "/prompt":
                    captured.append(kwargs["json"]["prompt"])
                    return {"prompt_id": "p1"}
                if path == "/history/p1":
                    return {
                        "p1": {
                            "outputs": {
                                "10": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}
                            }
                        }
                    }
                return {}

            def _request(self, method: str, path: str, **kwargs):
                class Resp:
                    content = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

                return Resp()

        client = RecordingClient("http://127.0.0.1:8188")
        client.generate_image(
            "A glowing harbour at dusk.",
            "blurry",
            engine="flux",
            flux_unet="flux1-dev-Q4_K_S.gguf",
            sampler_name="dpmpp_2m_sde",
            scheduler="karras",
            cfg=5.0,
        )
        self.assertEqual(len(captured), 1)
        ks = captured[0]["8"]["inputs"]
        self.assertEqual(ks["sampler_name"], "euler")
        self.assertEqual(ks["scheduler"], "simple")
        self.assertAlmostEqual(ks["cfg"], 1.0)

    def test_timeout_cancels_inflight_comfyui_prompt(self) -> None:
        cancelled: list[str] = []

        class SlowClient(ComfyUIClient):
            def _json(self, method: str, path: str, **kwargs):
                if path == "/prompt":
                    return {"prompt_id": "slow-1"}
                return {}

            def _cancel_prompt(self, prompt_id: str) -> None:
                cancelled.append(prompt_id)

        client = SlowClient("http://127.0.0.1:8188", poll_interval=0.01, generation_timeout=0.02)
        with self.assertRaises(Exception) as ctx:
            client.generate_image(
                "A harbour.",
                "",
                engine="flux",
                flux_unet="flux1-dev-Q4_K_S.gguf",
            )
        self.assertIn("timed out", str(ctx.exception).lower())
        self.assertEqual(cancelled, ["slow-1"])

    def test_ui_uses_narrative_model_friendly_names_and_art_engine_selectors(self) -> None:
        html = (REPO_ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
        js = (REPO_ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn("Narrative model", html)
        self.assertIn('id="art-engine-select"', html)
        self.assertIn('id="edit-art-engine"', html)
        self.assertIn('id="edit-model-select"', html)
        self.assertIn("Art engine", html)
        self.assertIn("formatModelDisplayName", js)
        self.assertIn("Server default (", js)
        self.assertNotIn("innerHTML", js)
        surprise_start = js.index("async function createSurpriseStory(")
        surprise_body = js[surprise_start : js.index("async function deleteStory(", surprise_start)]
        self.assertIn("elements.modelSelect", surprise_body)
        self.assertIn("elements.artEngineSelect", surprise_body)
        self.assertIn('editVisualStyle.addEventListener("change"', js)
        self.assertIn('editArtEngine.addEventListener("change"', js)
        self.assertIn('editModelSelect.addEventListener("change"', js)

    def test_hyper_flux_lora_auto_detected_with_8_steps_and_0125_strength(self) -> None:
        # When no explicit flux_lora is configured in settings, if ComfyUI reports
        # Hyper-FLUX.1-dev-8steps-lora.safetensors installed, automatically use it
        # at 8 steps and strength 0.125.
        self.app.state.settings = Settings(
            db_path=str(self.root / "test.db"),
            images_dir=str(self.root / "images"),
            ollama_model="test-model",
            comfyui_engine="flux",
            comfyui_flux_unet="flux1-dev-Q4_K_S.gguf",
        )
        self.comfy.list_loras = lambda: ["Hyper-FLUX.1-dev-8steps-lora.safetensors"]
        story = self.store.create_story("Fast Flux", style="photorealistic")
        msg = self.store.append_message(story.id, "assistant", "Sunlight pours through the tall windows.")

        resp = self.client.post(f"/api/stories/{story.id}/messages/{msg.id}/image")
        self.assertEqual(resp.status_code, 200, resp.text)
        call = self.comfy.generate_calls[-1]
        self.assertEqual(call["flux_lora"], "Hyper-FLUX.1-dev-8steps-lora.safetensors")
        self.assertAlmostEqual(call["flux_lora_strength"], 0.125)
        self.assertEqual(call["steps"], 8)


if __name__ == "__main__":
    unittest.main()
