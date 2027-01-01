"""TDD tests for spec 16: Image Lab (direct engine testing).

Spec: docs/specs/16-image-lab.md
Issue: #33

Stdlib unittest only. Ollama and ComfyUI are faked. No python-multipart:
reference uploads use a raw image body or JSON base64.
"""

from __future__ import annotations

import base64
import json
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.images.comfyui import ComfyUIClient
from app.main import create_app
from app.storage.sqlite import StoryStore
from tests.test_local_image_generation import (
    CHECKPOINT,
    PNG_BYTES,
    FakeComfyClient,
    FakeComfyServer,
    FakeOllamaClient,
    make_comfy_client,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = REPO_ROOT / "app" / "static"

LAB_REF = re.compile(r"^lab_ref_[0-9a-f]+\.png$")
LAB_OUT = re.compile(r"^lab_[0-9a-f]+\.png$")
TEXT_BYTES = b"this is not an image at all"

RESULT_KEYS = {
    "id", "filename", "url", "engine", "prompt", "negative_prompt", "width", "height",
    "steps", "cfg", "sampler", "scheduler", "seed", "reference_images",
    "reference_weight", "elapsed_seconds",
}


class LabComfyClient(FakeComfyClient):
    """FakeComfyClient with the IP-Adapter and Flux checks."""

    def __init__(self) -> None:
        super().__init__()
        self.ip_available = True
        self.flux_ok = True
        self.flux_unets = ["flux1-dev-Q4_K_S.gguf"]
        self.loras: list[str] = []
        self.uploads: list[str] = []
        self.upload_error: Exception | None = None

    def ip_adapter_available(self) -> bool:
        return self.ip_available

    def flux_available(self) -> bool:
        return self.flux_ok

    def list_flux_unets(self) -> list[str]:
        return list(self.flux_unets)

    def list_loras(self) -> list[str]:
        return list(self.loras)

    def upload_image(self, path) -> str:
        if self.upload_error is not None:
            raise self.upload_error
        self.uploads.append(str(path))
        return "uploaded_" + Path(path).name

    def free_memory(self) -> bool:
        return True


class LabTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "db" / "jiraiya_sense.db"
        self.images_dir = self.tmp / "images"
        self.store = StoryStore(self.db_path)
        self.ollama = FakeOllamaClient()
        self.comfy = LabComfyClient()
        self.settings = Settings(
            ollama_model="test-model",
            db_path=str(self.db_path),
            data_dir=str(self.tmp),
            images_dir=str(self.images_dir),
        )
        self.app = create_app(
            settings=self.settings,
            ollama_client=self.ollama,
            story_store=self.store,
            comfyui_client=self.comfy,
        )
        self.client = TestClient(self.app)

    def generate(self, **body):
        body.setdefault("prompt", "a red fox in snow, photo")
        return self.client.post("/api/image-lab/generate", json=body)

    def upload_ref(self) -> str:
        response = self.client.post(
            "/api/image-lab/references", content=PNG_BYTES, headers={"Content-Type": "image/png"}
        )
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["filename"]

    def table_counts(self) -> dict:
        connection = sqlite3.connect(self.db_path)
        try:
            counts = {}
            for table in ("stories", "messages", "characters"):
                counts[table] = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            return counts
        finally:
            connection.close()


# --------------------------------------------------------------------------
# Engines
# --------------------------------------------------------------------------


class EngineTests(LabTestCase):
    def engines(self) -> dict:
        response = self.client.get("/api/image-lab/engines")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        return {engine["id"]: engine for engine in data["engines"]} | {"_default": data.get("default_engine")}

    def test_lists_sdxl_and_flux_with_defaults(self):
        engines = self.engines()
        self.assertIn("sdxl", engines)
        self.assertIn("flux", engines)
        sdxl = engines["sdxl"]["defaults"]
        self.assertEqual((sdxl["width"], sdxl["height"], sdxl["steps"]), (768, 768, 20))
        self.assertAlmostEqual(sdxl["cfg"], 7.0)
        self.assertEqual((sdxl["sampler"], sdxl["scheduler"]), ("euler", "normal"))
        flux = engines["flux"]["defaults"]
        self.assertEqual(flux["steps"], 18)
        self.assertAlmostEqual(flux["cfg"], 3.5)
        self.assertEqual((flux["sampler"], flux["scheduler"]), ("euler", "simple"))
        self.assertEqual(engines["_default"], "sdxl")

    def test_defaults_follow_settings(self):
        self.app.state.settings = Settings(
            db_path=str(self.db_path),
            images_dir=str(self.images_dir),
            comfyui_width=832,
            comfyui_height=1216,
            comfyui_steps=28,
            comfyui_cfg=5.5,
            comfyui_sampler="dpmpp_2m",
            comfyui_scheduler="karras",
            comfyui_engine="flux",
            comfyui_flux_steps=22,
            comfyui_flux_guidance=4.0,
        )
        engines = self.engines()
        sdxl = engines["sdxl"]["defaults"]
        self.assertEqual((sdxl["width"], sdxl["height"], sdxl["steps"]), (832, 1216, 28))
        self.assertAlmostEqual(sdxl["cfg"], 5.5)
        self.assertEqual((sdxl["sampler"], sdxl["scheduler"]), ("dpmpp_2m", "karras"))
        self.assertEqual(engines["flux"]["defaults"]["steps"], 22)
        self.assertAlmostEqual(engines["flux"]["defaults"]["cfg"], 4.0)
        self.assertEqual(engines["_default"], "flux")

    def test_reference_support_depends_on_engine_and_ip_adapter(self):
        engines = self.engines()
        self.assertTrue(engines["sdxl"]["supports_references"])
        self.assertEqual(engines["sdxl"]["max_references"], 4)
        self.assertFalse(engines["flux"]["supports_references"])
        self.assertEqual(engines["flux"]["max_references"], 0)
        self.comfy.ip_available = False
        engines = self.engines()
        self.assertFalse(engines["sdxl"]["supports_references"])

    def test_availability_follows_comfyui_checks(self):
        engines = self.engines()
        self.assertTrue(engines["sdxl"]["available"])
        self.assertTrue(engines["flux"]["available"])
        self.comfy.flux_ok = False
        self.assertFalse(self.engines()["flux"]["available"])
        self.comfy.health_error = ConnectionError("offline")
        engines = self.engines()
        self.assertFalse(engines["sdxl"]["available"])
        self.assertFalse(engines["flux"]["available"])


# --------------------------------------------------------------------------
# Reference upload
# --------------------------------------------------------------------------


class ReferenceUploadTests(LabTestCase):
    def test_raw_png_upload(self):
        response = self.client.post(
            "/api/image-lab/references", content=PNG_BYTES, headers={"Content-Type": "image/png"}
        )
        self.assertEqual(response.status_code, 201, response.text)
        data = response.json()
        self.assertRegex(data["filename"], LAB_REF)
        self.assertEqual(data["url"], f"/api/images/{data['filename']}")
        self.assertEqual((self.images_dir / data["filename"]).read_bytes(), PNG_BYTES)
        served = self.client.get(data["url"])
        self.assertEqual(served.status_code, 200)

    def test_json_base64_upload(self):
        response = self.client.post(
            "/api/image-lab/references",
            json={"image_base64": "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode("ascii")},
        )
        self.assertEqual(response.status_code, 201, response.text)
        self.assertRegex(response.json()["filename"], LAB_REF)

    def test_rejects_non_image(self):
        response = self.client.post(
            "/api/image-lab/references", content=TEXT_BYTES, headers={"Content-Type": "image/png"}
        )
        self.assertEqual(response.status_code, 415, response.text)

    def test_rejects_empty_body(self):
        response = self.client.post(
            "/api/image-lab/references", content=b"", headers={"Content-Type": "image/png"}
        )
        self.assertEqual(response.status_code, 415, response.text)

    def test_rejects_too_large(self):
        big = PNG_BYTES + b"\x00" * (10 * 1024 * 1024)
        response = self.client.post(
            "/api/image-lab/references", content=big, headers={"Content-Type": "image/png"}
        )
        self.assertEqual(response.status_code, 413, response.text)

    def test_rejects_bad_base64_and_bad_json(self):
        response = self.client.post("/api/image-lab/references", json={"image_base64": "!!!not base64!!!"})
        self.assertEqual(response.status_code, 400, response.text)
        response = self.client.post("/api/image-lab/references", json={"wrong": "field"})
        self.assertEqual(response.status_code, 400, response.text)

    def test_upload_helpers_are_shared_with_portraits(self):
        shared = REPO_ROOT / "app" / "images" / "uploads.py"
        self.assertTrue(shared.is_file(), "expected shared upload helpers in app/images/uploads.py")
        portraits = (REPO_ROOT / "app" / "routes" / "portraits.py").read_text(encoding="utf-8")
        self.assertIn("uploads", portraits)


# --------------------------------------------------------------------------
# Generate
# --------------------------------------------------------------------------


class GenerateTests(LabTestCase):
    def test_sdxl_generate_returns_exact_settings(self):
        response = self.generate(
            engine="sdxl",
            prompt="  a red fox in snow, photo  ",
            negative_prompt="blurry",
            width=832,
            height=1216,
            steps=25,
            cfg=6.5,
            sampler="dpmpp_2m",
            scheduler="karras",
            seed=4242,
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertTrue(RESULT_KEYS <= set(data), RESULT_KEYS - set(data))
        self.assertRegex(data["filename"], LAB_OUT)
        self.assertEqual(data["url"], f"/api/images/{data['filename']}")
        self.assertEqual((self.images_dir / data["filename"]).read_bytes(), PNG_BYTES)
        self.assertEqual(data["engine"], "sdxl")
        self.assertEqual(data["prompt"], "a red fox in snow, photo")
        self.assertEqual(data["negative_prompt"], "blurry")
        self.assertEqual((data["width"], data["height"], data["steps"]), (832, 1216, 25))
        self.assertAlmostEqual(data["cfg"], 6.5)
        self.assertEqual((data["sampler"], data["scheduler"], data["seed"]), ("dpmpp_2m", "karras", 4242))
        self.assertEqual(data["reference_images"], [])
        self.assertAlmostEqual(data["reference_weight"], 0.55)
        self.assertIsInstance(data["elapsed_seconds"], (int, float))

        self.assertEqual(len(self.comfy.generate_calls), 1)
        call = self.comfy.generate_calls[0]
        self.assertEqual(call["positive_prompt"], "a red fox in snow, photo")
        self.assertEqual(call["negative_prompt"], "blurry")
        self.assertEqual(call["seed"], 4242)
        self.assertEqual((call["width"], call["height"], call["steps"]), (832, 1216, 25))
        self.assertAlmostEqual(call["cfg"], 6.5)
        self.assertEqual(call.get("sampler_name"), "dpmpp_2m")
        self.assertEqual(call.get("scheduler"), "karras")
        self.assertFalse(call.get("reference_images"))

    def test_prompt_is_verbatim_and_ollama_is_not_asked(self):
        story = self.store.create_story("Harbour", setup_prompt="fog", style="watercolor")
        prompt = "masterpiece, 1girl, watercolor style words typed by me, <lora:x:1>"
        response = self.generate(prompt=prompt)
        self.assertEqual(response.status_code, 200, response.text)
        call = self.comfy.generate_calls[0]
        self.assertEqual(call["positive_prompt"], prompt)
        self.assertEqual(call["negative_prompt"], "")
        self.assertEqual(response.json()["negative_prompt"], "")
        self.assertEqual(self.ollama.chat_calls, [])
        self.assertEqual(story.title, "Harbour")

    def test_defaults_and_random_seed(self):
        response = self.generate(engine="sdxl")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual((data["width"], data["height"], data["steps"]), (768, 768, 20))
        self.assertAlmostEqual(data["cfg"], 7.0)
        self.assertIsInstance(data["seed"], int)
        self.assertTrue(0 <= data["seed"] <= 2**32 - 1)
        self.assertEqual(self.comfy.generate_calls[0]["seed"], data["seed"])

    def test_flux_generate_uses_flux_defaults_and_exact_sampler(self):
        response = self.generate(engine="flux", sampler="dpmpp_2m", scheduler="karras", cfg=2.5)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["engine"], "flux")
        self.assertEqual(data["steps"], 18)
        call = self.comfy.generate_calls[0]
        self.assertEqual(call.get("engine"), "flux")
        self.assertEqual(call.get("sampler_name"), "dpmpp_2m")
        self.assertEqual(call.get("scheduler"), "karras")
        self.assertAlmostEqual(call.get("flux_guidance"), 2.5)
        self.assertTrue(call.get("exact_sampling"), "lab Flux runs must not rewrite sampler/scheduler")

    def test_flux_default_sampler(self):
        response = self.generate(engine="flux")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual((data["sampler"], data["scheduler"]), ("euler", "simple"))
        self.assertAlmostEqual(data["cfg"], 3.5)

    def test_validation_errors(self):
        bad_bodies = [
            {"prompt": ""},
            {"prompt": "   "},
            {"engine": "midjourney"},
            {"width": 770},
            {"height": 100},
            {"width": 2048},
            {"steps": 0},
            {"steps": 500},
            {"cfg": -1},
            {"cfg": 40},
            {"seed": -5},
            {"reference_weight": 3},
        ]
        for body in bad_bodies:
            with self.subTest(body=body):
                response = self.generate(**body)
                self.assertEqual(response.status_code, 422, response.text)
        missing = self.client.post("/api/image-lab/generate", json={"engine": "sdxl"})
        self.assertEqual(missing.status_code, 422, missing.text)
        self.assertEqual(self.comfy.generate_calls, [])

    def test_does_not_touch_story_rows(self):
        story = self.store.create_story("Harbour", setup_prompt="fog")
        self.store.add_character(story.id, "Bram", appearance="raincoat")
        self.store.append_message(story.id, "assistant", "Bram waves.")
        before = self.table_counts()
        response = self.generate()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.table_counts(), before)

    def test_progress_tracker_is_used_and_released(self):
        seen = []
        self.comfy.on_generate = lambda: seen.append(self.app.state.image_progress.snapshot())
        response = self.generate(steps=12)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(seen), 1)
        self.assertTrue(seen[0]["active"])
        self.assertFalse(self.app.state.image_progress.snapshot()["active"])

    def test_busy_tracker_returns_409(self):
        token = self.app.state.image_progress.begin(1, 1)
        self.addCleanup(self.app.state.image_progress.finish, token)
        response = self.generate()
        self.assertEqual(response.status_code, 409, response.text)


class ReferenceGenerateTests(LabTestCase):
    def test_sdxl_with_multiple_references_uploads_each_as_combined_set(self):
        refs = [self.upload_ref() for _ in range(3)]
        response = self.generate(engine="sdxl", reference_images=refs, reference_weight=0.7)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["reference_images"], refs)
        self.assertAlmostEqual(data["reference_weight"], 0.7)
        self.assertEqual(
            sorted(Path(p).name for p in self.comfy.uploads), sorted(refs)
        )
        call = self.comfy.generate_calls[0]
        self.assertEqual(
            call.get("reference_images"), ["uploaded_" + name for name in refs]
        )
        self.assertEqual(call.get("reference_mode"), "combined")
        self.assertAlmostEqual(call.get("reference_weight"), 0.7)

    def test_flux_with_references_is_rejected(self):
        ref = self.upload_ref()
        response = self.generate(engine="flux", reference_images=[ref])
        self.assertEqual(response.status_code, 422, response.text)
        self.assertIn("reference", response.text.lower())
        self.assertEqual(self.comfy.generate_calls, [])

    def test_too_many_references_rejected(self):
        refs = [self.upload_ref() for _ in range(5)]
        response = self.generate(engine="sdxl", reference_images=refs)
        self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.comfy.generate_calls, [])

    def test_unsafe_or_missing_reference_names_rejected(self):
        for name in ("../secret.png", "lab_ref_../../x.png", "portrait_abc.png", "lab_ref_deadbeef.png", "notes.txt"):
            with self.subTest(name=name):
                response = self.generate(engine="sdxl", reference_images=[name])
                self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.comfy.generate_calls, [])

    def test_ip_adapter_unavailable_fails_instead_of_falling_back(self):
        ref = self.upload_ref()
        self.comfy.ip_available = False
        response = self.generate(engine="sdxl", reference_images=[ref])
        self.assertEqual(response.status_code, 409, response.text)
        self.assertIn("ip-adapter", response.text.lower())
        self.assertEqual(self.comfy.generate_calls, [])

    def test_reference_upload_failure_is_an_error(self):
        from app.images.comfyui import ComfyUIError

        ref = self.upload_ref()
        self.comfy.upload_error = ComfyUIError("upload failed")
        response = self.generate(engine="sdxl", reference_images=[ref])
        self.assertEqual(response.status_code, 502, response.text)
        self.assertEqual(self.comfy.generate_calls, [])


# --------------------------------------------------------------------------
# ComfyUI workflows
# --------------------------------------------------------------------------


def nodes_of(workflow: dict, class_type: str) -> list[dict]:
    return [node for node in workflow.values() if node.get("class_type") == class_type]


class LabWorkflowTests(unittest.TestCase):
    def build(self, refs, weight=0.55):
        return ComfyUIClient.build_lab_reference_workflow(
            "a red fox in snow",
            "blurry",
            CHECKPOINT,
            refs,
            width=768,
            height=768,
            steps=20,
            cfg=7.0,
            seed=7,
            sampler_name="euler",
            scheduler="normal",
            reference_weight=weight,
        )

    def test_multiple_references_are_one_unmasked_batch(self):
        workflow = self.build(["front.png", "side.png", "back.png"], weight=0.8)
        loads = nodes_of(workflow, "LoadImage")
        self.assertEqual(sorted(n["inputs"]["image"] for n in loads), ["back.png", "front.png", "side.png"])
        self.assertEqual(len(nodes_of(workflow, "ImageBatch")), 2)
        adapters = nodes_of(workflow, "IPAdapterAdvanced")
        self.assertEqual(len(adapters), 1)
        self.assertNotIn("attn_mask", adapters[0]["inputs"])
        self.assertAlmostEqual(adapters[0]["inputs"]["weight"], 0.8)
        for masked in ("SolidMask", "FeatherMask", "MaskComposite"):
            self.assertEqual(nodes_of(workflow, masked), [])
        self.assertEqual(len(nodes_of(workflow, "IPAdapterUnifiedLoader")), 1)
        self.assertEqual(workflow["5"]["inputs"]["seed"], 7)
        self.assertEqual(workflow["2"]["inputs"]["text"], "a red fox in snow")
        self.assertEqual(workflow["3"]["inputs"]["text"], "blurry")

    def test_single_reference_needs_no_batch(self):
        workflow = self.build(["front.png"])
        self.assertEqual(len(nodes_of(workflow, "LoadImage")), 1)
        self.assertEqual(nodes_of(workflow, "ImageBatch"), [])
        adapters = nodes_of(workflow, "IPAdapterAdvanced")
        self.assertEqual(len(adapters), 1)
        self.assertNotIn("attn_mask", adapters[0]["inputs"])

    def test_generate_image_combined_mode_submits_lab_workflow(self):
        server = FakeComfyServer()
        client = make_comfy_client(server)
        client.generate_image(
            "a red fox",
            "blurry",
            checkpoint=CHECKPOINT,
            reference_images=["a.png", "b.png"],
            reference_mode="combined",
            reference_weight=0.6,
            seed=3,
        )
        workflow = server.submitted[0]["prompt"]
        self.assertEqual(len(nodes_of(workflow, "IPAdapterAdvanced")), 1)
        self.assertEqual(len(nodes_of(workflow, "ImageBatch")), 1)

    def test_generate_image_default_keeps_masked_story_workflow(self):
        server = FakeComfyServer()
        client = make_comfy_client(server)
        client.generate_image(
            "two people",
            "blurry",
            checkpoint=CHECKPOINT,
            reference_images=["a.png", "b.png"],
            seed=3,
        )
        workflow = server.submitted[0]["prompt"]
        self.assertEqual(len(nodes_of(workflow, "IPAdapterAdvanced")), 2)
        self.assertEqual(nodes_of(workflow, "ImageBatch"), [])

    def test_flux_exact_sampling_keeps_requested_sampler(self):
        server = FakeComfyServer()
        client = make_comfy_client(server)
        client.generate_image(
            "a red fox",
            "",
            engine="flux",
            flux_unet="flux1-dev-Q4_K_S.gguf",
            sampler_name="dpmpp_2m",
            scheduler="karras",
            exact_sampling=True,
        )
        sampler = nodes_of(server.submitted[0]["prompt"], "KSampler")[0]["inputs"]
        self.assertEqual(sampler["sampler_name"], "dpmpp_2m")
        self.assertEqual(sampler["scheduler"], "karras")


# --------------------------------------------------------------------------
# History
# --------------------------------------------------------------------------


class HistoryTests(LabTestCase):
    def test_history_lists_newest_first_and_persists(self):
        first = self.generate(prompt="first prompt", seed=1).json()
        second = self.generate(prompt="second prompt", seed=2, engine="flux").json()
        response = self.client.get("/api/image-lab/history")
        self.assertEqual(response.status_code, 200, response.text)
        runs = response.json()["runs"]
        self.assertEqual([run["prompt"] for run in runs], ["second prompt", "first prompt"])
        self.assertEqual(runs[0]["id"], second["id"])
        self.assertEqual(runs[1]["seed"], 1)
        self.assertTrue(RESULT_KEYS <= set(runs[0]))
        self.assertEqual(runs[1]["filename"], first["filename"])

        connection = sqlite3.connect(self.db_path)
        try:
            count = connection.execute("SELECT COUNT(*) FROM image_lab_runs").fetchone()[0]
        finally:
            connection.close()
        self.assertEqual(count, 2)

        # A fresh app on the same database still sees the history.
        app2 = create_app(
            settings=self.settings,
            ollama_client=FakeOllamaClient(),
            story_store=StoryStore(self.db_path),
            comfyui_client=LabComfyClient(),
        )
        runs2 = TestClient(app2).get("/api/image-lab/history").json()["runs"]
        self.assertEqual(len(runs2), 2)

    def test_history_keeps_references(self):
        refs = [self.upload_ref(), self.upload_ref()]
        self.generate(reference_images=refs)
        runs = self.client.get("/api/image-lab/history").json()["runs"]
        self.assertEqual(runs[0]["reference_images"], refs)

    def test_delete_history_item(self):
        run = self.generate().json()
        response = self.client.delete(f"/api/image-lab/history/{run['id']}")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.client.get("/api/image-lab/history").json()["runs"], [])
        self.assertEqual(self.client.delete(f"/api/image-lab/history/{run['id']}").status_code, 404)

    def test_failed_runs_are_not_recorded(self):
        self.generate(prompt="")
        self.assertEqual(self.client.get("/api/image-lab/history").json()["runs"], [])


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------


class LabUiTests(unittest.TestCase):
    def html(self) -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    def js(self) -> str:
        return (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    def test_html_has_image_lab_controls(self):
        html = self.html()
        for element_id in (
            "image-lab-button", "image-lab-panel", "image-lab-close-button",
            "image-lab-engine-select", "image-lab-prompt", "image-lab-negative-prompt",
            "image-lab-width", "image-lab-height", "image-lab-steps", "image-lab-cfg",
            "image-lab-sampler", "image-lab-scheduler", "image-lab-seed",
            "image-lab-random-seed", "image-lab-references", "image-lab-reference-input",
            "image-lab-reference-list", "image-lab-reference-weight",
            "image-lab-generate-button", "image-lab-progress", "image-lab-result",
            "image-lab-result-image", "image-lab-result-settings", "image-lab-history",
        ):
            with self.subTest(element_id=element_id):
                self.assertIn(f'id="{element_id}"', html)
        self.assertIn("Image Lab", html)
        self.assertRegex(html, r'id="image-lab-reference-input"[^>]*multiple|multiple[^>]*id="image-lab-reference-input"')

    def test_js_has_image_lab_functions_and_endpoints(self):
        js = self.js()
        for name in (
            "openImageLab", "loadImageLabEngines", "applyImageLabEngineDefaults",
            "uploadImageLabReferences", "generateImageLabImage", "loadImageLabHistory",
            "applyImageLabHistoryRun", "reuseImageLabSeed",
        ):
            with self.subTest(name=name):
                self.assertIn(name, js)
        for endpoint in (
            "/api/image-lab/engines", "/api/image-lab/references",
            "/api/image-lab/generate", "/api/image-lab/history",
        ):
            self.assertIn(endpoint, js)
        self.assertIn("supports_references", js)
        self.assertIn("/api/images/progress", js)
        self.assertIn("image-lightbox", js)

    def test_existing_lightbox_still_present(self):
        # Guard: passes before and after the change.
        self.assertIn('id="image-lightbox"', self.html())


if __name__ == "__main__":
    unittest.main()
