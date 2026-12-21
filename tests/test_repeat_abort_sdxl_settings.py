
"""Regression tests for the second live phone test of local image generation.

- Ollama HTTP 500 "prediction aborted, token repeat limit reached" on photos
- Lustify SDXL v2.0 needs 1024x1024, dpmpp_2m_sde/karras, 28 steps, CFG 5.0
- the full-screen "Prompt:" caption missing on the phone
"""

from __future__ import annotations

import json
import re
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from app import prompts
from app.config import Settings, load_settings
from app.images.comfyui import ComfyUIClient
from app.llm.ollama import OllamaConnectionError, OllamaError
from app.main import create_app
from app.storage import StoryStore
from tests.test_local_image_generation import (
    PROMPT_REPLY,
    FakeComfyClient,
    FakeOllamaClient,
    ImageApiTestCase,
    env_without_settings,
)
from unittest import mock
import os

REPO_ROOT = Path(__file__).resolve().parent.parent
START_PS1 = REPO_ROOT / "scripts" / "start.ps1"
STATIC_DIR = REPO_ROOT / "app" / "static"

REPEAT_ERROR = "Ollama returned HTTP 500: prediction aborted, token repeat limit reached"


class SequenceOllamaClient(FakeOllamaClient):
    """Fake Ollama whose chat replies/errors are taken from a sequence."""

    def __init__(self, outcomes):
        super().__init__()
        self.outcomes = list(outcomes)

    def chat(self, model, messages, options=None, format=None):
        outcome = self.outcomes.pop(0) if self.outcomes else self.reply
        self.chat_calls.append(
            {"model": model, "messages": [dict(m) for m in messages], "options": options, "format": format}
        )
        self.events.append("ollama_chat")
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class RepeatAbortRecoveryTests(ImageApiTestCase):
    def use(self, outcomes):
        self.ollama = SequenceOllamaClient(outcomes)
        self.app.state.ollama_client = self.ollama

    def test_repeat_abort_retries_without_json_format(self):
        self.use([OllamaError(REPEAT_ERROR), json.dumps(PROMPT_REPLY)])
        response = self.generate({})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(self.ollama.chat_calls), 2)
        self.assertEqual(self.ollama.chat_calls[0]["format"], "json")
        self.assertIsNone(self.ollama.chat_calls[1]["format"])
        self.assertEqual(response.json()["positive_prompt"], PROMPT_REPLY["positive_prompt"])

    def test_repeat_abort_twice_uses_scene_fallback(self):
        self.use([OllamaError(REPEAT_ERROR), OllamaError(REPEAT_ERROR)])
        response = self.generate({})
        self.assertEqual(response.status_code, 200, response.text)
        prompt = response.json()["positive_prompt"].lower()
        self.assertIn("wet ledger", prompt)
        self.assertEqual(len(self.comfy.generate_calls), 1)

    def test_retry_plain_text_reply_is_used(self):
        self.use([
            OllamaError(REPEAT_ERROR),
            "positive_prompt: watercolor, weathered sailor in a yellow raincoat, wet ledger, pier\n"
            "negative_prompt: blurry, text",
        ])
        response = self.generate({})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertIn("yellow raincoat", data["positive_prompt"])
        self.assertNotIn("positive_prompt:", data["positive_prompt"])
        self.assertEqual(data["negative_prompt"], "blurry, text")

    def test_generic_ollama_error_still_502_without_retry(self):
        self.ollama.error = OllamaError("bad")
        response = self.generate({})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(len(self.ollama.chat_calls), 1)
        self.assertEqual(self.comfy.generate_calls, [])

    def test_retry_generic_error_returns_502(self):
        self.use([OllamaError(REPEAT_ERROR), OllamaError("bad")])
        self.assertEqual(self.generate({}).status_code, 502)

    def test_retry_connection_error_returns_503(self):
        self.use([OllamaError(REPEAT_ERROR), OllamaConnectionError("refused")])
        self.assertEqual(self.generate({}).status_code, 503)

    def test_image_prompt_options_are_tight(self):
        self.generate()
        options = self.ollama.chat_calls[0]["options"]
        self.assertLessEqual(options["num_predict"], 220)
        self.assertGreaterEqual(options["repeat_penalty"], 1.15)


class ParseImagePromptResponseTests(unittest.TestCase):
    def test_json_object(self):
        self.assertEqual(
            prompts.parse_image_prompt_response(json.dumps(PROMPT_REPLY)), PROMPT_REPLY
        )

    def test_fenced_json(self):
        fence = chr(96) * 3
        text = fence + "json\n" + json.dumps(PROMPT_REPLY) + "\n" + fence
        self.assertEqual(prompts.parse_image_prompt_response(text), PROMPT_REPLY)

    def test_labelled_plain_text(self):
        parsed = prompts.parse_image_prompt_response(
            "Positive prompt: anime, red hair, forest\nNegative prompt: blurry"
        )
        self.assertEqual(parsed["positive_prompt"], "anime, red hair, forest")
        self.assertEqual(parsed["negative_prompt"], "blurry")

    def test_unlabelled_tag_list(self):
        parsed = prompts.parse_image_prompt_response("anime, red hair, forest, dusk")
        self.assertEqual(parsed["positive_prompt"], "anime, red hair, forest, dusk")

    def test_refusal_and_prose_return_none(self):
        self.assertIsNone(prompts.parse_image_prompt_response("Sorry, I cannot help with that."))
        self.assertIsNone(prompts.parse_image_prompt_response(""))
        self.assertIsNone(prompts.parse_image_prompt_response("[1, 2]"))


class ComfyUISamplerTests(unittest.TestCase):
    @staticmethod
    def sampler(workflow):
        return [n for n in workflow.values() if n["class_type"] == "KSampler"][0]["inputs"]

    def test_default_sampler_is_backward_compatible(self):
        wf = ComfyUIClient.build_txt2img_workflow("p", "n", "c.safetensors")
        sampler = self.sampler(wf)
        self.assertEqual(sampler["sampler_name"], "euler")
        self.assertEqual(sampler["scheduler"], "normal")
        latent = [n for n in wf.values() if n["class_type"] == "EmptyLatentImage"][0]["inputs"]
        self.assertEqual((latent["width"], latent["height"]), (768, 768))
        self.assertEqual(sampler["steps"], 20)
        self.assertEqual(sampler["cfg"], 7.0)

    def test_sampler_and_scheduler_arguments(self):
        wf = ComfyUIClient.build_txt2img_workflow(
            "p", "n", "c.safetensors", width=1024, height=1024, steps=28, cfg=5.0,
            sampler_name="dpmpp_2m_sde", scheduler="karras",
        )
        sampler = self.sampler(wf)
        self.assertEqual(sampler["sampler_name"], "dpmpp_2m_sde")
        self.assertEqual(sampler["scheduler"], "karras")
        self.assertEqual(sampler["steps"], 28)
        self.assertEqual(sampler["cfg"], 5.0)


class SamplerRecordingComfy(FakeComfyClient):
    def __init__(self):
        super().__init__()
        self.workflows = []

    def generate_image(self, positive_prompt, negative_prompt, checkpoint=None, **kwargs):
        self.workflows.append(
            ComfyUIClient.build_txt2img_workflow(
                positive_prompt,
                negative_prompt,
                checkpoint or "c.safetensors",
                **{k: v for k, v in kwargs.items() if k in ("width", "height", "steps", "cfg", "sampler_name", "scheduler")},
            )
        )
        return super().generate_image(positive_prompt, negative_prompt, checkpoint, **kwargs)


class RenderSettingsTests(ImageApiTestCase):
    def setUp(self):
        super().setUp()
        self.recording = SamplerRecordingComfy()
        self.app.state.comfyui_client = self.recording

    def sampler(self):
        wf = self.recording.workflows[-1]
        return ComfyUISamplerTests.sampler(wf)

    def latent(self):
        wf = self.recording.workflows[-1]
        return [n for n in wf.values() if n["class_type"] == "EmptyLatentImage"][0]["inputs"]

    def test_settings_defaults_keep_legacy_render(self):
        self.assertEqual(self.generate({}).status_code, 200)
        sampler = self.sampler()
        self.assertEqual((self.latent()["width"], self.latent()["height"]), (768, 768))
        self.assertEqual(sampler["steps"], 20)
        self.assertEqual(sampler["cfg"], 7.0)
        self.assertEqual(sampler["sampler_name"], "euler")
        self.assertEqual(sampler["scheduler"], "normal")

    def test_env_settings_drive_render_when_body_omits_them(self):
        self.app.state.settings = replace(
            self.app.state.settings,
            comfyui_width=1024,
            comfyui_height=1024,
            comfyui_steps=28,
            comfyui_cfg=5.0,
            comfyui_sampler="dpmpp_2m_sde",
            comfyui_scheduler="karras",
        )
        self.assertEqual(self.generate({}).status_code, 200)
        sampler = self.sampler()
        self.assertEqual((self.latent()["width"], self.latent()["height"]), (1024, 1024))
        self.assertEqual(sampler["steps"], 28)
        self.assertEqual(sampler["cfg"], 5.0)
        self.assertEqual(sampler["sampler_name"], "dpmpp_2m_sde")
        self.assertEqual(sampler["scheduler"], "karras")

    def test_request_body_overrides_settings(self):
        self.app.state.settings = replace(self.app.state.settings, comfyui_width=1024, comfyui_steps=28)
        self.generate({"width": 512, "steps": 10})
        self.assertEqual(self.latent()["width"], 512)
        self.assertEqual(self.sampler()["steps"], 10)
        self.assertEqual(self.latent()["height"], 768)


class RenderSettingsConfigTests(unittest.TestCase):
    def load(self, **overrides):
        env = env_without_settings(**overrides)
        for name in ("COMFYUI_WIDTH", "COMFYUI_HEIGHT", "COMFYUI_STEPS", "COMFYUI_CFG", "COMFYUI_SAMPLER", "COMFYUI_SCHEDULER"):
            if name not in overrides:
                env.pop(name, None)
        with mock.patch.dict(os.environ, env, clear=True):
            return load_settings()

    def test_defaults(self):
        s = self.load()
        self.assertEqual((s.comfyui_width, s.comfyui_height, s.comfyui_steps), (768, 768, 20))
        self.assertEqual(s.comfyui_cfg, 7.0)
        self.assertEqual((s.comfyui_sampler, s.comfyui_scheduler), ("euler", "normal"))
        self.assertEqual(Settings().comfyui_sampler, "euler")

    def test_env_overrides(self):
        s = self.load(
            COMFYUI_WIDTH="1024", COMFYUI_HEIGHT="1024", COMFYUI_STEPS="28",
            COMFYUI_CFG="5.0", COMFYUI_SAMPLER="dpmpp_2m_sde", COMFYUI_SCHEDULER="karras",
        )
        self.assertEqual((s.comfyui_width, s.comfyui_height, s.comfyui_steps), (1024, 1024, 28))
        self.assertEqual(s.comfyui_cfg, 5.0)
        self.assertEqual((s.comfyui_sampler, s.comfyui_scheduler), ("dpmpp_2m_sde", "karras"))

    def test_invalid_values_fall_back(self):
        s = self.load(COMFYUI_WIDTH="wide", COMFYUI_CFG="abc", COMFYUI_STEPS=" ")
        self.assertEqual(s.comfyui_width, 768)
        self.assertEqual(s.comfyui_cfg, 7.0)
        self.assertEqual(s.comfyui_steps, 20)


class StartScriptRenderSettingsTests(unittest.TestCase):
    def setUp(self):
        text = START_PS1.read_text(encoding="utf-8-sig")
        self.code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))

    def test_lustify_defaults_set_when_unset(self):
        expected = {
            "COMFYUI_WIDTH": "1024",
            "COMFYUI_HEIGHT": "1024",
            "COMFYUI_STEPS": "28",
            "COMFYUI_CFG": "5.0",
            "COMFYUI_SAMPLER": "dpmpp_2m_sde",
            "COMFYUI_SCHEDULER": "karras",
        }
        for name, value in expected.items():
            self.assertRegex(self.code, r'"' + name + r'"\s*=\s*"' + re.escape(value) + r'"', name)
        self.assertIn("IsNullOrWhiteSpace($current)", self.code)
        self.assertLess(self.code.find("$lustifyDefaults"), self.code.find("-m uvicorn"))

    def test_powershell_51_compatible_syntax(self):
        for bad in ("??", "&&", "||", "?."):
            self.assertNotIn(bad, self.code)


class ImagePromptStorageTests(ImageApiTestCase):
    def stored(self):
        return [m for m in self.store.list_messages(self.story.id) if m.id == self.assistant_msg.id][0]

    def test_generate_persists_prompt(self):
        data = self.generate({}).json()
        self.assertEqual(self.stored().image_prompt, data["positive_prompt"])
        self.assertEqual(data["message"]["image_prompt"], data["positive_prompt"])
        loaded = self.client.get("/api/stories/" + str(self.story.id)).json()
        by_id = {m["id"]: m for m in loaded["messages"]}
        self.assertEqual(by_id[self.assistant_msg.id]["image_prompt"], data["positive_prompt"])

    def test_regenerate_updates_prompt(self):
        self.generate({})
        self.ollama.reply = json.dumps({"positive_prompt": "watercolor, a lighthouse in fog", "negative_prompt": "blurry"})
        data = self.generate({}).json()
        self.assertEqual(self.stored().image_prompt, data["positive_prompt"])
        self.assertIn("lighthouse", self.stored().image_prompt)

    def test_messages_without_photo_have_no_prompt(self):
        self.assertIsNone(self.stored().image_prompt)
        loaded = self.client.get("/api/stories/" + str(self.story.id)).json()
        self.assertEqual(
            set(loaded["messages"][0]),
            {"id", "story_id", "role", "content", "image_path", "created_at"},
        )

    def test_set_message_image_without_prompt_keeps_prompt(self):
        self.store.set_message_image(self.story.id, self.assistant_msg.id, "a.png", image_prompt="kept prompt")
        self.store.set_message_image(self.story.id, self.assistant_msg.id, "b.png")
        self.assertEqual(self.stored().image_prompt, "kept prompt")
        self.assertEqual(self.stored().image_path, "b.png")


class ImagePromptMigrationTests(unittest.TestCase):
    def test_existing_database_gets_image_prompt_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "old.db"
            conn = sqlite3.connect(db)
            conn.executescript(
                """
                CREATE TABLE stories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL,
                    setup_prompt TEXT NOT NULL DEFAULT '', story_memory TEXT NOT NULL DEFAULT '',
                    style TEXT NOT NULL DEFAULT 'photorealistic', model TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    story_id INTEGER NOT NULL REFERENCES stories(id) ON DELETE CASCADE,
                    role TEXT NOT NULL, content TEXT NOT NULL, image_path TEXT, created_at TEXT NOT NULL
                );
                INSERT INTO stories (title, created_at, updated_at) VALUES ('Old', 't', 't');
                INSERT INTO messages (story_id, role, content, image_path, created_at)
                    VALUES (1, 'assistant', 'Old scene.', 'old.png', 't');
                """
            )
            conn.commit()
            conn.close()

            store = StoryStore(db)
            messages = store.list_messages(1)
            self.assertEqual(messages[0].image_path, "old.png")
            self.assertIsNone(messages[0].image_prompt)
            store.set_message_image(1, messages[0].id, "new.png", image_prompt="a prompt")
            # Reopening runs the migration again without error.
            reopened = StoryStore(db).list_messages(1)
            self.assertEqual(reopened[0].image_prompt, "a prompt")
            self.assertEqual(reopened[0].image_path, "new.png")


class StaticCacheHeaderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        tmp = Path(self._tmp.name)
        settings = Settings(db_path=str(tmp / "db.sqlite"), data_dir=str(tmp), images_dir=str(tmp / "images"))
        self.client = TestClient(create_app(settings=settings, ollama_client=FakeOllamaClient(), comfyui_client=FakeComfyClient()))

    def test_static_app_js_is_revalidated(self):
        response = self.client.get("/static/app.js")
        self.assertEqual(response.status_code, 200)
        self.assertIn("no-cache", response.headers.get("cache-control", ""))

    def test_static_css_and_index_are_revalidated(self):
        for path in ("/static/styles.css", "/"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200, path)
            self.assertIn("no-cache", response.headers.get("cache-control", ""), path)

    def test_api_responses_are_not_changed(self):
        response = self.client.get("/api/health")
        self.assertNotIn("no-cache", response.headers.get("cache-control", ""))


class LightboxPromptFromApiTests(unittest.TestCase):
    def test_js_reads_image_prompt_from_message(self):
        js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn("message.image_prompt", js)
        self.assertIn("showLightboxCaption", js)
        self.assertNotIn("innerHTML", js)


if __name__ == "__main__":
    unittest.main()
