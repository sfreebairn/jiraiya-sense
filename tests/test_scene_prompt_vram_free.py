"""Regression tests for the scene prompt fix and ComfyUI VRAM release.

Covers the two issues from the first live GTX 1080 Ti phone test:
- photos ignored the scene ("just a random woman")
- Ollama HTTP 500 "prediction aborted, token repeat limit reached" after a photo
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from app import prompts
from app.images import comfyui, vram
from app.storage import StoryStore
from tests.test_local_image_generation import (
    PNG_BYTES,
    FakeComfyClient,
    ImageApiTestCase,
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "app" / "static"


class RecordingTransport(httpx.BaseTransport):
    def __init__(self, status_code: int = 200, error: Exception | None = None) -> None:
        self.requests: list[httpx.Request] = []
        self.status_code = status_code
        self.error = error

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return httpx.Response(self.status_code, request=request)


class FreeMemoryClientTests(unittest.TestCase):
    def test_free_memory_posts_unload_request(self) -> None:
        transport = RecordingTransport()
        client = comfyui.ComfyUIClient("http://127.0.0.1:8188/", transport=transport)
        self.assertIs(client.free_memory(), True)
        self.assertEqual(len(transport.requests), 1)
        request = transport.requests[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(str(request.url), "http://127.0.0.1:8188/free")
        self.assertEqual(
            json.loads(request.content), {"unload_models": True, "free_memory": True}
        )

    def test_free_memory_swallows_connection_errors(self) -> None:
        transport = RecordingTransport(error=httpx.ConnectError("refused"))
        client = comfyui.ComfyUIClient("http://127.0.0.1:8188", transport=transport)
        self.assertIs(client.free_memory(), False)

    def test_free_memory_swallows_http_errors(self) -> None:
        transport = RecordingTransport(status_code=500)
        client = comfyui.ComfyUIClient("http://127.0.0.1:8188", transport=transport)
        self.assertIs(client.free_memory(), False)


class FakeFreeClient:
    def __init__(self, events: list[str], error: Exception | None = None) -> None:
        self.events = events
        self.error = error
        self.free_calls = 0

    def free_memory(self) -> bool:
        self.free_calls += 1
        self.events.append("comfy_free")
        if self.error is not None:
            raise self.error
        return True


class FakeUnloader:
    def unload_model(self, model: str) -> None:
        pass


class VRAMReleaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = vram.VRAMManager()
        self.events: list[str] = []

    def test_frees_comfyui_after_successful_job(self) -> None:
        comfy = FakeFreeClient(self.events)

        def job():
            self.events.append("job")
            return PNG_BYTES

        result = self.manager.run_image_job(FakeUnloader(), "m", job, comfyui_client=comfy)
        self.assertEqual(result, PNG_BYTES)
        self.assertEqual(self.events, ["job", "comfy_free"])
        self.assertFalse(self.manager.busy)

    def test_frees_comfyui_when_job_raises(self) -> None:
        comfy = FakeFreeClient(self.events)

        def boom():
            self.events.append("job")
            raise comfyui.ComfyUIError("render failed")

        with self.assertRaises(comfyui.ComfyUIError):
            self.manager.run_image_job(FakeUnloader(), "m", boom, comfyui_client=comfy)
        self.assertEqual(self.events, ["job", "comfy_free"])
        self.assertFalse(self.manager.busy)

    def test_free_failure_does_not_break_job_or_lock(self) -> None:
        comfy = FakeFreeClient(self.events, error=RuntimeError("free failed"))
        self.assertEqual(
            self.manager.run_image_job(FakeUnloader(), "m", lambda: "ok", comfyui_client=comfy),
            "ok",
        )
        self.assertFalse(self.manager.busy)
        self.assertEqual(self.manager.run_image_job(FakeUnloader(), "m", lambda: "again"), "again")

    def test_client_without_free_memory_still_works(self) -> None:
        self.assertEqual(
            self.manager.run_image_job(FakeUnloader(), "m", lambda: "ok", comfyui_client=object()),
            "ok",
        )

    def test_release_before_chat_skips_while_image_job_runs(self) -> None:
        comfy = FakeFreeClient(self.events)
        state = type("State", (), {"comfyui_client": comfy, "vram_manager": self.manager})()
        self.manager._lock.acquire()
        try:
            vram.release_comfyui_memory_before_chat(state)
        finally:
            self.manager._lock.release()
        self.assertEqual(comfy.free_calls, 0)
        vram.release_comfyui_memory_before_chat(state)
        self.assertEqual(comfy.free_calls, 1)


class FreeingComfyClient(FakeComfyClient):
    def __init__(self) -> None:
        super().__init__()
        self.free_calls = 0

    def free_memory(self) -> bool:
        self.free_calls += 1
        if self.events is not None:
            self.events.append("comfy_free")
        return True


class ImageApiVRAMReleaseTests(ImageApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.freeing = FreeingComfyClient()
        self.freeing.generate_calls = self.comfy.generate_calls
        self.app.state.comfyui_client = self.freeing

    def test_generate_frees_comfyui_after_render(self) -> None:
        self.assertEqual(self.generate().status_code, 200)
        self.assertGreaterEqual(self.freeing.free_calls, 1)

    def test_generate_frees_comfyui_after_render_failure(self) -> None:
        self.freeing.generate_error = comfyui.ComfyUIError("boom")
        self.assertEqual(self.generate().status_code, 502)
        self.assertGreaterEqual(self.freeing.free_calls, 1)

    def test_prompt_step_frees_comfyui_before_ollama(self) -> None:
        self.freeing.events = self.ollama.events
        self.generate()
        events = self.ollama.events
        self.assertIn("comfy_free", events)
        self.assertLess(events.index("comfy_free"), events.index("ollama_chat"))

    def test_image_prompt_request_limits_output(self) -> None:
        self.generate()
        options = self.ollama.chat_calls[0]["options"]
        self.assertIsInstance(options, dict)
        self.assertGreater(options.get("num_predict", 0), 0)
        self.assertGreater(options.get("repeat_penalty", 0), 1.0)
        self.assertEqual(self.ollama.chat_calls[0]["format"], "json")


class ChatFreesComfyUITests(ImageApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.freeing = FreeingComfyClient()
        self.app.state.comfyui_client = self.freeing

    def test_stream_chat_frees_comfyui(self) -> None:
        response = self.client.post(
            f"/api/stories/{self.story.id}/messages/stream", json={"content": "Hi"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertGreaterEqual(self.freeing.free_calls, 1)

    def test_non_stream_chat_frees_comfyui(self) -> None:
        self.ollama.reply = "Old Bram nods."
        response = self.client.post(
            f"/api/stories/{self.story.id}/messages", json={"content": "Hi"}
        )
        self.assertEqual(response.status_code, 201, response.text)
        self.assertGreaterEqual(self.freeing.free_calls, 1)

    def test_chat_works_when_free_memory_raises(self) -> None:
        def boom():
            raise RuntimeError("comfy down")

        self.freeing.free_memory = boom
        self.ollama.reply = "Old Bram nods."
        response = self.client.post(
            f"/api/stories/{self.story.id}/messages", json={"content": "Hi"}
        )
        self.assertEqual(response.status_code, 201, response.text)


class ScenePromptQualityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = StoryStore(Path(self._tmp.name) / "db.sqlite")
        self.story = self.store.create_story(
            "A",
            setup_prompt="A foggy harbour town at dusk.",
            story_memory="The harbour master vanished.",
            style="photorealistic",
        )
        self.store.add_character(self.story.id, "Old Bram", appearance="weathered face, yellow raincoat")
        self.target = self.store.append_message(
            self.story.id,
            "assistant",
            'Old Bram waves from the pier, holding a wet ledger. "You came," he says.',
        )

    def test_builder_asks_for_short_visual_tags(self) -> None:
        messages = prompts.build_scene_image_prompt_messages(
            self.story,
            self.store.list_characters(self.story.id),
            [self.target],
            self.target,
        )
        system = messages[0]["content"].lower()
        for token in ("comma-separated", "60 words", "appearance", "setting", "camera"):
            self.assertIn(token, system)
        self.assertIn("foggy harbour town at dusk", messages[1]["content"])

    def test_fallback_puts_style_and_appearance_before_scene(self) -> None:
        prompt = prompts.finalize_scene_prompt(
            self.target.content,
            self.story,
            self.store.list_characters(self.story.id),
            self.target,
            from_model=False,
        )
        lowered = prompt.lower()
        self.assertTrue(lowered.startswith("photorealistic"), prompt)
        self.assertLess(lowered.index("yellow raincoat"), lowered.index("wet ledger"))
        self.assertNotIn("you came", lowered)

    def test_model_prompt_gets_style_when_missing_and_is_capped(self) -> None:
        long_prompt = "a woman standing, " + ", ".join(f"detail{i}" for i in range(120))
        prompt = prompts.finalize_scene_prompt(
            long_prompt,
            self.story,
            self.store.list_characters(self.story.id),
            self.target,
            from_model=True,
        )
        self.assertTrue(prompt.lower().startswith("photorealistic"), prompt)
        self.assertLessEqual(len(prompt.split()), prompts.MAX_SCENE_PROMPT_WORDS)

    def test_model_prompt_with_style_is_unchanged(self) -> None:
        original = "a foggy harbour at night, watercolor, weathered sailor"
        story = self.store.create_story("B", style="watercolor")
        self.assertEqual(
            prompts.finalize_scene_prompt(original, story, [], self.target, from_model=True),
            original,
        )


class ApiPromptFinalizationTests(ImageApiTestCase):
    def test_fallback_prompt_leads_with_style_and_appearance(self) -> None:
        self.ollama.reply = "Sorry, I cannot help with that."
        data = self.generate().json()
        prompt = data["positive_prompt"].lower()
        self.assertTrue(prompt.startswith("watercolor"), prompt)
        self.assertLess(prompt.index("yellow raincoat"), prompt.index("wet ledger"))
        self.assertEqual(self.comfy.generate_calls[0]["positive_prompt"], data["positive_prompt"])


class LightboxCaptionTests(unittest.TestCase):
    def test_js_shows_prompt_caption_without_inner_html(self) -> None:
        js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn("lightbox-caption", js)
        self.assertIn("positive_prompt", js)
        self.assertIn("showLightboxCaption", js)
        self.assertNotIn("innerHTML", js)

    def test_css_styles_caption(self) -> None:
        css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
        self.assertIn(".lightbox-caption", css)


if __name__ == "__main__":
    unittest.main()
