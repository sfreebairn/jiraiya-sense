"""Tests for local image generation and VRAM handoff (Issues #21-#24).

Spec: docs/specs/09-local-image-generation.md

Covers:
- #21 config, ComfyUI adapter, /api/images/health, setup check
- #22 VRAM handoff manager
- #23 scene prompt builder, image generation API, image serving, storage
- #24 mobile UI (Generate photo button, inline images, lightbox)

Stdlib unittest only. ComfyUI and Ollama are faked (httpx.MockTransport or
stand-in objects), each test uses a tempfile directory for its database and
images, so no network calls are made and the real data/ folder is untouched.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import re
import tempfile
import threading
import unittest
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from unittest import mock
from urllib.parse import parse_qs

import httpx
from fastapi.testclient import TestClient

from app.config import Settings, load_settings
from app.llm.ollama import OllamaConnectionError, OllamaError
from app.main import create_app
from app.storage import StoryStore

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "app" / "static"

COMFY_URL = "http://127.0.0.1:8188"
CHECKPOINT = "dreamshaper_8.safetensors"
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"fake-png-data-for-tests"

SETTINGS_MODEL = "settings-model:latest"
STORY_MODEL = "story-model:latest"

PROMPT_REPLY = {
    "positive_prompt": "a foggy harbour at night, watercolor, weathered sailor in a yellow raincoat",
    "negative_prompt": "blurry, text, watermark",
}


def load_comfyui():
    return importlib.import_module("app.images.comfyui")


def load_vram():
    return importlib.import_module("app.images.vram")


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


class FakeComfyServer:
    """httpx.MockTransport handler emulating the ComfyUI HTTP API."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.checkpoints = [CHECKPOINT, "other_model.safetensors"]
        self.offline = False
        self.prompt_status = 200
        self.history_polls_before_done = 0
        self.submitted: list[dict] = []
        self._polls = 0
        self.output = {"filename": "jiraiya_sense_00001_.png", "subfolder": "", "type": "output"}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.offline:
            raise httpx.ConnectError("connection refused", request=request)
        path = request.url.path
        if path == "/system_stats":
            return httpx.Response(200, json={"system": {"comfyui_version": "0.3.0"}, "devices": []})
        if path == "/object_info/CheckpointLoaderSimple":
            return httpx.Response(
                200,
                json={
                    "CheckpointLoaderSimple": {
                        "input": {"required": {"ckpt_name": [list(self.checkpoints)]}}
                    }
                },
            )
        if path == "/prompt" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            self.submitted.append(body)
            if self.prompt_status != 200:
                return httpx.Response(self.prompt_status, json={"error": "invalid workflow"})
            self._polls = 0
            return httpx.Response(200, json={"prompt_id": "pid-1", "number": 1, "node_errors": {}})
        if path.startswith("/history/"):
            self._polls += 1
            if self._polls <= self.history_polls_before_done:
                return httpx.Response(200, json={})
            return httpx.Response(
                200,
                json={
                    "pid-1": {
                        "outputs": {"9": {"images": [dict(self.output)]}},
                        "status": {"status_str": "success", "completed": True},
                    }
                },
            )
        if path == "/view":
            return httpx.Response(200, content=PNG_BYTES, headers={"content-type": "image/png"})
        return httpx.Response(404, json={"error": "not found"})

    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


def make_comfy_client(server: FakeComfyServer):
    comfyui = load_comfyui()
    return comfyui.ComfyUIClient(COMFY_URL, transport=server.transport, poll_interval=0)


class FakeComfyClient:
    """Stand-in for ComfyUIClient used by API tests."""

    def __init__(self) -> None:
        self.checkpoints = [CHECKPOINT]
        self.health_error: Exception | None = None
        self.generate_error: Exception | None = None
        self.generate_calls: list[dict[str, Any]] = []
        self.events: list[str] | None = None
        self.png = PNG_BYTES
        self.on_generate = None

    def health(self) -> dict:
        if self.health_error is not None:
            raise self.health_error
        return {"system": {}}

    def list_checkpoints(self) -> list[str]:
        if self.health_error is not None:
            raise self.health_error
        return list(self.checkpoints)

    def generate_image(self, positive_prompt, negative_prompt, checkpoint=None, **kwargs) -> bytes:
        self.generate_calls.append(
            {
                "positive_prompt": positive_prompt,
                "negative_prompt": negative_prompt,
                "checkpoint": checkpoint,
                **kwargs,
            }
        )
        if self.events is not None:
            self.events.append("comfy_generate")
        if self.on_generate is not None:
            self.on_generate()
        if self.generate_error is not None:
            raise self.generate_error
        return self.png


class FakeOllamaClient:
    def __init__(self, reply: str | None = None) -> None:
        self.reply = json.dumps(PROMPT_REPLY) if reply is None else reply
        self.error: Exception | None = None
        self.unload_error: Exception | None = None
        self.models = ["first-installed:latest"]
        self.chat_calls: list[dict[str, Any]] = []
        self.unload_calls: list[str] = []
        self.events: list[str] = []

    def list_models(self) -> list[str]:
        return list(self.models)

    def chat(self, model, messages, options=None, format=None) -> str:
        self.chat_calls.append(
            {"model": model, "messages": [dict(m) for m in messages], "options": options, "format": format}
        )
        self.events.append("ollama_chat")
        if self.error is not None:
            raise self.error
        return self.reply

    def chat_stream(self, model, messages, options=None):
        yield "..."

    def unload_model(self, model: str) -> None:
        self.unload_calls.append(model)
        self.events.append("ollama_unload")
        if self.unload_error is not None:
            raise self.unload_error

    def prompt_text(self) -> str:
        assert self.chat_calls, "no Ollama call recorded"
        return "\n".join(str(m.get("content", "")) for m in self.chat_calls[-1]["messages"])


# --------------------------------------------------------------------------
# HTML / CSS helpers
# --------------------------------------------------------------------------

VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
}


class _TreeParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = {"tag": "#root", "attrs": {}, "children": [], "parent": None, "text": ""}
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = {
            "tag": tag,
            "attrs": {k: (v if v is not None else "") for k, v in attrs},
            "children": [],
            "parent": self.stack[-1],
            "text": "",
        }
        self.stack[-1]["children"].append(node)
        if tag not in VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index]["tag"] == tag:
                del self.stack[index:]
                return

    def handle_data(self, data):
        self.stack[-1]["text"] += data


def parse_html(html: str) -> dict:
    parser = _TreeParser()
    parser.feed(html)
    parser.close()
    return parser.root


def walk(node: dict):
    for child in node["children"]:
        yield child
        yield from walk(child)


def find_by_id(root: dict, element_id: str) -> dict | None:
    for node in walk(root):
        if node["attrs"].get("id") == element_id:
            return node
    return None


def parse_css(css: str) -> list[tuple[str, dict[str, str]]]:
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    rules: list[tuple[str, dict[str, str]]] = []

    def parse_block(text: str) -> None:
        pos = 0
        while True:
            brace = text.find("{", pos)
            if brace == -1:
                return
            prelude = text[pos:brace].strip()
            depth = 1
            end = brace + 1
            while end < len(text) and depth:
                if text[end] == "{":
                    depth += 1
                elif text[end] == "}":
                    depth -= 1
                end += 1
            body = text[brace + 1 : end - 1]
            if prelude.startswith("@media") or prelude.startswith("@supports"):
                parse_block(body)
            elif not prelude.startswith("@"):
                decls: dict[str, str] = {}
                for decl in body.split(";"):
                    if ":" in decl:
                        prop, value = decl.split(":", 1)
                        decls[prop.strip().lower()] = " ".join(value.split())
                for selector in prelude.split(","):
                    rules.append((" ".join(selector.split()), decls))
            pos = end

    parse_block(css)
    return rules


def decls_for(rules, predicate) -> list[dict[str, str]]:
    return [d for sel, d in rules if predicate(sel)]


def px(value: str | None) -> float | None:
    if not value:
        return None
    match = re.match(r"\s*([\d.]+)px", value)
    return float(match.group(1)) if match else None


SETTING_ENV_VARS = (
    "JIRAIYA_HOST", "JIRAIYA_PORT", "OLLAMA_BASE_URL", "OLLAMA_MODEL",
    "IMAGE_BACKEND_URL", "DATA_DIR", "JIRAIYA_DB_PATH",
    "COMFYUI_URL", "COMFYUI_CHECKPOINT", "IMAGES_DIR",
)


def env_without_settings(**overrides: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in SETTING_ENV_VARS}
    env.update(overrides)
    return env


# --------------------------------------------------------------------------
# #21 Config
# --------------------------------------------------------------------------


class ConfigTests(unittest.TestCase):
    def load(self, **overrides: str) -> Settings:
        with mock.patch.dict(os.environ, env_without_settings(**overrides), clear=True):
            return load_settings()

    def test_settings_has_new_image_fields(self) -> None:
        settings = Settings()
        for name in ("comfyui_url", "comfyui_checkpoint", "images_dir", "image_backend_url"):
            self.assertTrue(hasattr(settings, name), f"Settings missing {name}")

    def test_comfyui_defaults(self) -> None:
        settings = self.load()
        self.assertEqual(settings.comfyui_url, "http://127.0.0.1:8188")
        self.assertEqual(settings.comfyui_checkpoint, "")
        self.assertEqual(Path(settings.images_dir).as_posix(), "data/images")

    def test_comfyui_url_env(self) -> None:
        settings = self.load(COMFYUI_URL="http://localhost:8199")
        self.assertEqual(settings.comfyui_url, "http://localhost:8199")

    def test_comfyui_url_falls_back_to_image_backend_url(self) -> None:
        settings = self.load(IMAGE_BACKEND_URL="http://localhost:7860")
        self.assertEqual(settings.comfyui_url, "http://localhost:7860")
        self.assertEqual(settings.image_backend_url, "http://localhost:7860")

    def test_comfyui_url_wins_over_image_backend_url(self) -> None:
        settings = self.load(COMFYUI_URL="http://localhost:8199", IMAGE_BACKEND_URL="http://localhost:7860")
        self.assertEqual(settings.comfyui_url, "http://localhost:8199")

    def test_checkpoint_and_images_dir_env(self) -> None:
        settings = self.load(COMFYUI_CHECKPOINT=CHECKPOINT, IMAGES_DIR="custom/pics")
        self.assertEqual(settings.comfyui_checkpoint, CHECKPOINT)
        self.assertEqual(Path(settings.images_dir).as_posix(), "custom/pics")

    def test_images_dir_follows_data_dir(self) -> None:
        settings = self.load(DATA_DIR="my-data")
        self.assertEqual(Path(settings.images_dir).as_posix(), "my-data/images")


# --------------------------------------------------------------------------
# #21 ComfyUI adapter
# --------------------------------------------------------------------------


class ComfyUIClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.comfyui = load_comfyui()
        self.server = FakeComfyServer()
        self.client = make_comfy_client(self.server)

    def test_error_classes(self) -> None:
        self.assertTrue(issubclass(self.comfyui.ComfyUIError, Exception))
        self.assertTrue(issubclass(self.comfyui.ComfyUIConnectionError, self.comfyui.ComfyUIError))

    def test_health_returns_system_stats(self) -> None:
        data = self.client.health()
        self.assertIsInstance(data, dict)
        self.assertIn("/system_stats", self.server.paths())

    def test_health_offline_raises_connection_error(self) -> None:
        self.server.offline = True
        with self.assertRaises(self.comfyui.ComfyUIConnectionError):
            self.client.health()

    def test_health_non_200_raises_comfy_error(self) -> None:
        def handler(request):
            return httpx.Response(500, text="boom")

        client = self.comfyui.ComfyUIClient(COMFY_URL, transport=httpx.MockTransport(handler))
        with self.assertRaises(self.comfyui.ComfyUIError):
            client.health()

    def test_list_checkpoints(self) -> None:
        self.assertEqual(self.client.list_checkpoints(), [CHECKPOINT, "other_model.safetensors"])
        self.assertIn("/object_info/CheckpointLoaderSimple", self.server.paths())

    def test_list_checkpoints_offline_raises_connection_error(self) -> None:
        self.server.offline = True
        with self.assertRaises(self.comfyui.ComfyUIConnectionError):
            self.client.list_checkpoints()

    def workflow(self, **kwargs) -> dict:
        return self.client.build_txt2img_workflow(
            "a castle on a hill", "blurry", CHECKPOINT, **kwargs
        )

    @staticmethod
    def nodes(workflow: dict, class_type: str) -> list[tuple[str, dict]]:
        return [(nid, n) for nid, n in workflow.items() if n.get("class_type") == class_type]

    def test_workflow_contains_standard_nodes(self) -> None:
        wf = self.workflow()
        for class_type in ("CheckpointLoaderSimple", "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage"):
            self.assertEqual(len(self.nodes(wf, class_type)), 1, class_type)
        self.assertEqual(len(self.nodes(wf, "CLIPTextEncode")), 2)
        for node in wf.values():
            self.assertIsInstance(node.get("inputs"), dict)

    def test_workflow_uses_prompts_checkpoint_and_size(self) -> None:
        wf = self.workflow(width=512, height=640, steps=12, cfg=5.5, seed=42)
        ckpt_id, ckpt = self.nodes(wf, "CheckpointLoaderSimple")[0]
        self.assertEqual(ckpt["inputs"]["ckpt_name"], CHECKPOINT)
        texts = {n["inputs"]["text"] for _, n in self.nodes(wf, "CLIPTextEncode")}
        self.assertEqual(texts, {"a castle on a hill", "blurry"})
        _, latent = self.nodes(wf, "EmptyLatentImage")[0]
        self.assertEqual(latent["inputs"]["width"], 512)
        self.assertEqual(latent["inputs"]["height"], 640)
        _, sampler = self.nodes(wf, "KSampler")[0]
        self.assertEqual(sampler["inputs"]["steps"], 12)
        self.assertEqual(float(sampler["inputs"]["cfg"]), 5.5)
        self.assertEqual(sampler["inputs"]["seed"], 42)

    def test_workflow_links_are_wired(self) -> None:
        wf = self.workflow()
        ckpt_id = self.nodes(wf, "CheckpointLoaderSimple")[0][0]
        pos_id = [nid for nid, n in self.nodes(wf, "CLIPTextEncode") if n["inputs"]["text"] == "a castle on a hill"][0]
        neg_id = [nid for nid, n in self.nodes(wf, "CLIPTextEncode") if n["inputs"]["text"] == "blurry"][0]
        latent_id = self.nodes(wf, "EmptyLatentImage")[0][0]
        sampler_id, sampler = self.nodes(wf, "KSampler")[0]
        decode_id, decode = self.nodes(wf, "VAEDecode")[0]
        _, save = self.nodes(wf, "SaveImage")[0]
        self.assertEqual(sampler["inputs"]["model"][0], ckpt_id)
        self.assertEqual(sampler["inputs"]["positive"][0], pos_id)
        self.assertEqual(sampler["inputs"]["negative"][0], neg_id)
        self.assertEqual(sampler["inputs"]["latent_image"][0], latent_id)
        self.assertEqual(decode["inputs"]["samples"][0], sampler_id)
        self.assertEqual(decode["inputs"]["vae"], [ckpt_id, 2])
        self.assertEqual(save["inputs"]["images"][0], decode_id)

    def test_workflow_random_seed_when_none(self) -> None:
        _, sampler = self.nodes(self.workflow(), "KSampler")[0]
        self.assertIsInstance(sampler["inputs"]["seed"], int)

    def test_generate_image_returns_png_bytes(self) -> None:
        self.server.history_polls_before_done = 2
        png = self.client.generate_image("pos", "neg", checkpoint=CHECKPOINT)
        self.assertEqual(png, PNG_BYTES)
        paths = self.server.paths()
        self.assertIn("/prompt", paths)
        self.assertIn("/history/pid-1", paths)
        self.assertIn("/view", paths)
        self.assertLess(paths.index("/prompt"), paths.index("/view"))

    def test_generate_image_submits_workflow_with_prompts(self) -> None:
        self.client.generate_image("sunset over dunes", "ugly", checkpoint=CHECKPOINT)
        self.assertTrue(self.server.submitted)
        workflow = self.server.submitted[0]["prompt"]
        texts = {n["inputs"]["text"] for n in workflow.values() if n.get("class_type") == "CLIPTextEncode"}
        self.assertEqual(texts, {"sunset over dunes", "ugly"})

    def test_generate_image_downloads_with_view_params(self) -> None:
        self.server.output = {"filename": "out 1.png", "subfolder": "sub", "type": "output"}
        self.client.generate_image("pos", "neg", checkpoint=CHECKPOINT)
        view = [r for r in self.server.requests if r.url.path == "/view"][0]
        params = parse_qs(view.url.query.decode())
        self.assertEqual(params.get("filename"), ["out 1.png"])
        self.assertEqual(params.get("subfolder"), ["sub"])
        self.assertEqual(params.get("type"), ["output"])

    def test_generate_image_auto_picks_first_checkpoint(self) -> None:
        self.client.generate_image("pos", "neg")
        workflow = self.server.submitted[0]["prompt"]
        ckpts = [n["inputs"]["ckpt_name"] for n in workflow.values() if n.get("class_type") == "CheckpointLoaderSimple"]
        self.assertEqual(ckpts, [CHECKPOINT])

    def test_generate_image_blank_checkpoint_auto_picks(self) -> None:
        self.client.generate_image("pos", "neg", checkpoint="")
        self.assertTrue(self.server.submitted)

    def test_generate_image_without_installed_checkpoints_raises(self) -> None:
        self.server.checkpoints = []
        with self.assertRaises(self.comfyui.ComfyUIError):
            self.client.generate_image("pos", "neg")

    def test_generate_image_offline_raises_connection_error(self) -> None:
        self.server.offline = True
        with self.assertRaises(self.comfyui.ComfyUIConnectionError):
            self.client.generate_image("pos", "neg", checkpoint=CHECKPOINT)

    def test_generate_image_rejected_workflow_raises_comfy_error(self) -> None:
        self.server.prompt_status = 400
        with self.assertRaises(self.comfyui.ComfyUIError) as ctx:
            self.client.generate_image("pos", "neg", checkpoint=CHECKPOINT)
        self.assertNotIsInstance(ctx.exception, self.comfyui.ComfyUIConnectionError)


# --------------------------------------------------------------------------
# #22 VRAM manager
# --------------------------------------------------------------------------


class FakeUnloader:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[str] = []
        self.error = error

    def unload_model(self, model: str) -> None:
        self.calls.append(model)
        if self.error is not None:
            raise self.error


class VRAMManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vram = load_vram()
        self.manager = self.vram.VRAMManager()

    def test_busy_error_class(self) -> None:
        self.assertTrue(issubclass(self.vram.VRAMBusyError, Exception))

    def test_unloads_model_before_running_job(self) -> None:
        ollama = FakeUnloader()
        order: list[str] = []

        def job():
            order.append("unload" if ollama.calls else "no-unload")
            order.append("job")
            return "png"

        result = self.manager.run_image_job(ollama, STORY_MODEL, job)
        self.assertEqual(result, "png")
        self.assertEqual(ollama.calls, [STORY_MODEL])
        self.assertEqual(order, ["unload", "job"])

    def test_skips_unload_when_model_blank(self) -> None:
        for model in (None, "", "   "):
            ollama = FakeUnloader()
            self.assertEqual(self.manager.run_image_job(ollama, model, lambda: 1), 1)
            self.assertEqual(ollama.calls, [])

    def test_unload_failure_is_non_fatal(self) -> None:
        for error in (OllamaConnectionError("down"), OllamaError("bad"), RuntimeError("x")):
            ollama = FakeUnloader(error=error)
            ran = []
            result = self.manager.run_image_job(ollama, STORY_MODEL, lambda: ran.append(1) or "ok")
            self.assertEqual(result, "ok")
            self.assertEqual(ran, [1])

    def test_concurrent_job_raises_busy(self) -> None:
        ollama = FakeUnloader()
        started = threading.Event()
        release = threading.Event()
        outcome: dict[str, Any] = {}

        def slow_job():
            started.set()
            release.wait(5)
            return "first"

        def runner():
            outcome["first"] = self.manager.run_image_job(ollama, STORY_MODEL, slow_job)

        thread = threading.Thread(target=runner)
        thread.start()
        try:
            self.assertTrue(started.wait(5))
            second_ran = []
            with self.assertRaises(self.vram.VRAMBusyError):
                self.manager.run_image_job(ollama, STORY_MODEL, lambda: second_ran.append(1))
            self.assertEqual(second_ran, [])
        finally:
            release.set()
            thread.join(5)
        self.assertEqual(outcome.get("first"), "first")
        # Lock released afterwards.
        self.assertEqual(self.manager.run_image_job(ollama, STORY_MODEL, lambda: "again"), "again")

    def test_lock_released_when_job_raises(self) -> None:
        ollama = FakeUnloader()

        def boom():
            raise ValueError("kaboom")

        with self.assertRaises(ValueError):
            self.manager.run_image_job(ollama, STORY_MODEL, boom)
        self.assertEqual(self.manager.run_image_job(ollama, STORY_MODEL, lambda: "ok"), "ok")


# --------------------------------------------------------------------------
# Shared API test case
# --------------------------------------------------------------------------


class ImageApiTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "db" / "jiraiya_sense.db"
        self.images_dir = self.tmp / "images"
        self.store = StoryStore(self.db_path)
        self.ollama = FakeOllamaClient()
        self.comfy = FakeComfyClient()
        self.vram = load_vram().VRAMManager()
        settings = Settings(
            ollama_model=SETTINGS_MODEL,
            db_path=str(self.db_path),
            data_dir=str(self.tmp),
            images_dir=str(self.images_dir),
        )
        kwargs: dict[str, Any] = {}
        params = inspect.signature(create_app).parameters
        if "comfyui_client" in params:
            kwargs["comfyui_client"] = self.comfy
        if "vram_manager" in params:
            kwargs["vram_manager"] = self.vram
        self.app = create_app(
            settings=settings,
            ollama_client=self.ollama,
            story_store=self.store,
            **kwargs,
        )
        # Also allow implementations that only attach these on app.state.
        self.app.state.comfyui_client = self.comfy
        if getattr(self.app.state, "vram_manager", None) is None:
            self.app.state.vram_manager = self.vram
        self.client = TestClient(self.app)

        self.story = self.store.create_story(
            "Harbour Mystery",
            setup_prompt="A foggy harbour town.",
            story_memory="The harbour master vanished.",
            style="watercolor",
            model=STORY_MODEL,
        )
        self.store.add_character(
            self.story.id, "Old Bram", appearance="weathered face, yellow raincoat", notes="sailor"
        )
        self.user_msg = self.store.append_message(self.story.id, "user", "I walk to the pier.")
        self.assistant_msg = self.store.append_message(
            self.story.id, "assistant", "Old Bram waves from the pier, holding a wet ledger."
        )

    def image_url(self, story_id=None, message_id=None) -> str:
        story_id = self.story.id if story_id is None else story_id
        message_id = self.assistant_msg.id if message_id is None else message_id
        return f"/api/stories/{story_id}/messages/{message_id}/image"

    def generate(self, body: Any = None, **kw):
        if body is None:
            return self.client.post(self.image_url(**kw))
        return self.client.post(self.image_url(**kw), json=body)

    def saved_pngs(self) -> list[Path]:
        if not self.images_dir.exists():
            return []
        return sorted(self.images_dir.glob("*.png"))


# --------------------------------------------------------------------------
# #21 health endpoint + app wiring
# --------------------------------------------------------------------------


class ImageHealthTests(ImageApiTestCase):
    def test_create_app_accepts_and_attaches_clients(self) -> None:
        params = inspect.signature(create_app).parameters
        self.assertIn("comfyui_client", params)
        self.assertIn("vram_manager", params)
        self.assertIs(self.app.state.comfyui_client, self.comfy)
        self.assertIsNotNone(getattr(self.app.state, "vram_manager", None))

    def test_health_online(self) -> None:
        response = self.client.get("/api/images/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIs(data["available"], True)
        self.assertEqual(data["url"], "http://127.0.0.1:8188")
        self.assertEqual(data["checkpoints"], [CHECKPOINT])
        self.assertEqual(data["selected_checkpoint"], CHECKPOINT)
        self.assertIsNone(data["error"])

    def test_health_uses_configured_checkpoint(self) -> None:
        self.app.state.settings = Settings(
            ollama_model=SETTINGS_MODEL,
            db_path=str(self.db_path),
            images_dir=str(self.images_dir),
            comfyui_checkpoint="custom.safetensors",
        )
        data = self.client.get("/api/images/health").json()
        self.assertEqual(data["selected_checkpoint"], "custom.safetensors")

    def test_health_offline_returns_200(self) -> None:
        comfyui = load_comfyui()
        self.comfy.health_error = comfyui.ComfyUIConnectionError("refused")
        response = self.client.get("/api/images/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIs(data["available"], False)
        self.assertEqual(data["checkpoints"], [])
        self.assertIsInstance(data["error"], str)
        self.assertTrue(data["error"])

    def test_health_comfy_error_returns_200(self) -> None:
        comfyui = load_comfyui()
        self.comfy.health_error = comfyui.ComfyUIError("HTTP 500")
        response = self.client.get("/api/images/health")
        self.assertEqual(response.status_code, 200)
        self.assertIs(response.json()["available"], False)


# --------------------------------------------------------------------------
# #21 setup check
# --------------------------------------------------------------------------


class SetupCheckComfyUITests(unittest.TestCase):
    def test_check_comfyui_ok_when_reachable(self) -> None:
        from app import setup_check

        result = setup_check.check_comfyui(COMFY_URL, fetch_stats=lambda url: {"system": {}})
        self.assertEqual(result.name, "ComfyUI")
        self.assertEqual(result.status, "ok")

    def test_check_comfyui_warns_when_unreachable(self) -> None:
        from app import setup_check

        def boom(url):
            raise ConnectionError("refused")

        result = setup_check.check_comfyui(COMFY_URL, fetch_stats=boom)
        self.assertEqual(result.status, "warn")
        self.assertRegex(result.detail.lower(), r"comfyui")

    def test_run_checks_list_unchanged(self) -> None:
        from app import setup_check

        source = inspect.getsource(setup_check.run_checks)
        self.assertNotIn("check_comfyui", source)


# --------------------------------------------------------------------------
# #23 storage
# --------------------------------------------------------------------------


class StorageImageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = StoryStore(Path(self._tmp.name) / "db.sqlite")
        self.story = self.store.create_story("A")
        self.other = self.store.create_story("B")
        self.msg = self.store.append_message(self.story.id, "assistant", "scene")

    def test_set_message_image_persists(self) -> None:
        self.assertTrue(hasattr(self.store, "set_message_image"))
        updated = self.store.set_message_image(self.story.id, self.msg.id, "story_1_msg_1_abcd1234.png")
        self.assertEqual(updated.image_path, "story_1_msg_1_abcd1234.png")
        self.assertEqual(updated.content, "scene")
        reloaded = self.store.list_messages(self.story.id)[0]
        self.assertEqual(reloaded.image_path, "story_1_msg_1_abcd1234.png")

    def test_set_message_image_missing_story(self) -> None:
        with self.assertRaises(LookupError):
            self.store.set_message_image(9999, self.msg.id, "x.png")

    def test_set_message_image_missing_message(self) -> None:
        with self.assertRaises(LookupError):
            self.store.set_message_image(self.story.id, 9999, "x.png")

    def test_set_message_image_wrong_story(self) -> None:
        with self.assertRaises(LookupError):
            self.store.set_message_image(self.other.id, self.msg.id, "x.png")
        self.assertIsNone(self.store.list_messages(self.story.id)[0].image_path)


# --------------------------------------------------------------------------
# #23 prompt builder
# --------------------------------------------------------------------------


class ScenePromptBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = StoryStore(Path(self._tmp.name) / "db.sqlite")
        self.story = self.store.create_story("A", story_memory="The harbour master vanished.", style="anime")
        self.store.add_character(self.story.id, "Old Bram", appearance="weathered face, yellow raincoat")
        self.earlier = self.store.append_message(self.story.id, "user", "I step onto the creaking pier.")
        self.target = self.store.append_message(self.story.id, "assistant", "A lantern swings above the ledger.")

    def build(self):
        from app import prompts

        return prompts.build_scene_image_prompt_messages(
            self.story,
            self.store.list_characters(self.story.id),
            self.store.list_messages(self.story.id),
            self.target,
        )

    def text(self) -> str:
        messages = self.build()
        return "\n".join(m["content"] for m in messages)

    def test_returns_chat_messages(self) -> None:
        messages = self.build()
        self.assertIsInstance(messages, list)
        self.assertTrue(messages)
        for m in messages:
            self.assertIn(m["role"], ("system", "user", "assistant"))
            self.assertIsInstance(m["content"], str)

    def test_requests_json_positive_and_negative(self) -> None:
        text = self.text()
        self.assertIn("positive_prompt", text)
        self.assertIn("negative_prompt", text)
        self.assertIn("JSON", text)

    def test_includes_target_scene(self) -> None:
        self.assertIn("A lantern swings above the ledger.", self.text())

    def test_includes_visual_style(self) -> None:
        self.assertIn("anime", self.text().lower())

    def test_includes_character_appearance(self) -> None:
        text = self.text()
        self.assertIn("Old Bram", text)
        self.assertIn("yellow raincoat", text)

    def test_includes_recent_context(self) -> None:
        self.assertIn("creaking pier", self.text())


# --------------------------------------------------------------------------
# #23 image generation API
# --------------------------------------------------------------------------


class GenerateImageApiTests(ImageApiTestCase):
    def stored_image_path(self):
        return [m for m in self.store.list_messages(self.story.id) if m.id == self.assistant_msg.id][0].image_path

    def test_generate_success_without_body(self) -> None:
        response = self.generate()
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        filename = data["message"]["image_path"]
        self.assertIsInstance(filename, str)
        self.assertRegex(filename, "^story_" + str(self.story.id) + "_msg_" + str(self.assistant_msg.id) + "_[0-9a-f]{8}" + re.escape(".png") + "$")
        self.assertEqual(data["image_url"], "/api/images/" + filename)
        self.assertEqual(data["message"]["id"], self.assistant_msg.id)
        self.assertEqual(data["positive_prompt"], PROMPT_REPLY["positive_prompt"])
        self.assertEqual(data["negative_prompt"], PROMPT_REPLY["negative_prompt"])

    def test_generate_saves_png_and_persists_filename(self) -> None:
        data = self.generate({}).json()
        filename = data["message"]["image_path"]
        self.assertEqual((self.images_dir / filename).read_bytes(), PNG_BYTES)
        self.assertEqual(self.stored_image_path(), filename)
        loaded = self.client.get(f"/api/stories/{self.story.id}").json()
        paths = {m["id"]: m["image_path"] for m in loaded["messages"]}
        self.assertEqual(paths[self.assistant_msg.id], filename)

    def test_prompt_step_uses_json_format_and_story_model(self) -> None:
        self.generate()
        self.assertTrue(self.ollama.chat_calls)
        call = self.ollama.chat_calls[0]
        self.assertEqual(call["format"], "json")
        self.assertEqual(call["model"], STORY_MODEL)
        text = self.ollama.prompt_text()
        self.assertIn("wet ledger", text)
        self.assertIn("yellow raincoat", text)

    def test_request_model_overrides_story_model(self) -> None:
        self.generate({"model": "request-model:latest"})
        self.assertEqual(self.ollama.chat_calls[0]["model"], "request-model:latest")
        self.assertEqual(self.ollama.unload_calls, ["request-model:latest"])

    def test_ollama_unloaded_before_comfyui_runs(self) -> None:
        self.comfy.events = self.ollama.events
        self.generate()
        events = self.ollama.events
        self.assertIn("comfy_generate", events)
        self.assertLess(events.index("ollama_chat"), events.index("ollama_unload"))
        self.assertLess(events.index("ollama_unload"), events.index("comfy_generate"))
        self.assertEqual(self.ollama.unload_calls, [STORY_MODEL])

    def test_prompts_passed_to_comfyui(self) -> None:
        self.generate()
        self.assertEqual(len(self.comfy.generate_calls), 1)
        call = self.comfy.generate_calls[0]
        self.assertEqual(call["positive_prompt"], PROMPT_REPLY["positive_prompt"])
        self.assertEqual(call["negative_prompt"], PROMPT_REPLY["negative_prompt"])

    def test_request_options_passed_to_comfyui(self) -> None:
        self.generate({"checkpoint": "custom.safetensors", "width": 512, "height": 640, "steps": 10, "cfg": 6.0})
        call = self.comfy.generate_calls[0]
        self.assertEqual(call["checkpoint"], "custom.safetensors")
        self.assertEqual(call["width"], 512)
        self.assertEqual(call["height"], 640)
        self.assertEqual(call["steps"], 10)
        self.assertEqual(float(call["cfg"]), 6.0)

    def test_fenced_json_reply_is_parsed(self) -> None:
        self.ollama.reply = "~~~json\n" + json.dumps(PROMPT_REPLY) + "\n~~~"
        self.ollama.reply = self.ollama.reply.replace("~~~", "\x60\x60\x60")
        data = self.generate().json()
        self.assertEqual(data["positive_prompt"], PROMPT_REPLY["positive_prompt"])

    def test_invalid_json_falls_back_to_scene_text(self) -> None:
        self.ollama.reply = "Sorry, I cannot help with that."
        response = self.generate()
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertIn("wet ledger", data["positive_prompt"])
        self.assertTrue(data["negative_prompt"].strip())
        self.assertEqual(self.comfy.generate_calls[0]["positive_prompt"], data["positive_prompt"])

    def test_regenerate_replaces_image(self) -> None:
        first = self.generate().json()["message"]["image_path"]
        second = self.generate().json()["message"]["image_path"]
        self.assertNotEqual(first, second)
        self.assertEqual(self.stored_image_path(), second)

    def test_missing_story_404(self) -> None:
        response = self.generate(story_id=9999)
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.comfy.generate_calls, [])

    def test_missing_message_404(self) -> None:
        response = self.generate(message_id=9999)
        self.assertEqual(response.status_code, 404)

    def test_message_from_other_story_404(self) -> None:
        other = self.store.create_story("Other")
        response = self.generate(story_id=other.id, message_id=self.assistant_msg.id)
        self.assertEqual(response.status_code, 404)

    def test_ollama_connection_error_503(self) -> None:
        self.ollama.error = OllamaConnectionError("refused")
        response = self.generate()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.comfy.generate_calls, [])

    def test_ollama_error_502(self) -> None:
        self.ollama.error = OllamaError("bad")
        response = self.generate()
        self.assertEqual(response.status_code, 502)
        self.assertEqual(self.comfy.generate_calls, [])

    def test_comfyui_offline_503_and_no_change(self) -> None:
        comfyui = load_comfyui()
        self.comfy.generate_error = comfyui.ComfyUIConnectionError("refused")
        response = self.generate()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.saved_pngs(), [])
        self.assertIsNone(self.stored_image_path())

    def test_comfyui_error_502(self) -> None:
        comfyui = load_comfyui()
        self.comfy.generate_error = comfyui.ComfyUIError("no checkpoint installed")
        response = self.generate()
        self.assertEqual(response.status_code, 502)

    def test_busy_returns_409(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def slow_job():
            started.set()
            release.wait(5)

        thread = threading.Thread(
            target=lambda: self.app.state.vram_manager.run_image_job(self.ollama, None, slow_job)
        )
        thread.start()
        try:
            self.assertTrue(started.wait(5))
            response = self.generate()
            self.assertEqual(response.status_code, 409, response.text)
            self.assertEqual(self.comfy.generate_calls, [])
        finally:
            release.set()
            thread.join(5)
        self.assertEqual(self.generate().status_code, 200)

    def test_lock_released_after_comfyui_failure(self) -> None:
        comfyui = load_comfyui()
        self.comfy.generate_error = comfyui.ComfyUIError("boom")
        self.assertEqual(self.generate().status_code, 502)
        self.comfy.generate_error = None
        self.assertEqual(self.generate().status_code, 200)


# --------------------------------------------------------------------------
# #23 serving images
# --------------------------------------------------------------------------


class ServeImageTests(ImageApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.images_dir.mkdir(parents=True, exist_ok=True)
        (self.images_dir / "story_1_msg_2_abcd1234.png").write_bytes(PNG_BYTES)
        (self.images_dir / "notes.txt").write_text("secret")

    def test_serves_png(self) -> None:
        response = self.client.get("/api/images/story_1_msg_2_abcd1234.png")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"].split(";")[0], "image/png")
        self.assertEqual(response.content, PNG_BYTES)

    def test_generated_image_round_trip(self) -> None:
        data = self.generate().json()
        response = self.client.get(data["image_url"])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, PNG_BYTES)

    def test_missing_file_404(self) -> None:
        self.assertEqual(self.client.get("/api/images/missing_1234.png").status_code, 404)

    def test_rejects_traversal(self) -> None:
        for name in ("..%2F..%2Fdb%2Fjiraiya_sense.db", "..%5Csecret.png", "%2e%2e"):
            response = self.client.get("/api/images/" + name)
            self.assertIn(response.status_code, (400, 404), name)
            self.assertNotEqual(response.content, PNG_BYTES)

    def test_rejects_hidden_and_non_png(self) -> None:
        (self.images_dir / ".hidden.png").write_bytes(PNG_BYTES)
        for name in (".hidden.png", "notes.txt"):
            response = self.client.get("/api/images/" + name)
            self.assertIn(response.status_code, (400, 404), name)
            self.assertNotEqual(response.content, b"secret")


# --------------------------------------------------------------------------
# #24 mobile UI
# --------------------------------------------------------------------------


class ImageUiTestCase(unittest.TestCase):
    def html(self) -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    def js(self) -> str:
        return (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    def css(self) -> str:
        return (STATIC_DIR / "styles.css").read_text(encoding="utf-8")


class LightboxHtmlTests(ImageUiTestCase):
    def test_lightbox_markup(self) -> None:
        root = parse_html(self.html())
        lightbox = find_by_id(root, "image-lightbox")
        self.assertIsNotNone(lightbox, "missing #image-lightbox")
        self.assertIn("hidden", lightbox["attrs"])
        image = find_by_id(root, "lightbox-image")
        close = find_by_id(root, "lightbox-close-button")
        self.assertIsNotNone(image)
        self.assertIsNotNone(close)
        self.assertEqual(image["tag"], "img")
        self.assertEqual(close["tag"], "button")
        for node in (image, close):
            parents = []
            p = node["parent"]
            while p is not None:
                parents.append(p)
                p = p["parent"]
            self.assertIn(lightbox, parents)


class ImageJsTests(ImageUiTestCase):
    def test_js_renders_generate_photo_button(self) -> None:
        js = self.js()
        self.assertIn("generate-photo-button", js)
        self.assertIn("Generate photo", js)

    def test_js_shows_generating_state(self) -> None:
        js = self.js()
        self.assertRegex(js, r"Generating photo|Freeing VRAM")
        self.assertIn("disabled", js)

    def test_js_calls_image_endpoint(self) -> None:
        js = self.js()
        self.assertIn("/image", js)
        self.assertRegex(js, r"/messages/")
        self.assertIn("POST", js)

    def test_js_renders_inline_image(self) -> None:
        js = self.js()
        self.assertIn("message-image", js)
        self.assertIn("/api/images/", js)
        self.assertIn("image_path", js)
        self.assertIn("Generated scene illustration", js)

    def test_js_offers_regenerate(self) -> None:
        self.assertIn("Regenerate photo", self.js())

    def test_js_lightbox_behaviour(self) -> None:
        js = self.js()
        for token in ("image-lightbox", "lightbox-image", "lightbox-close-button"):
            self.assertIn(token, js)

    def test_js_handles_offline_and_busy(self) -> None:
        js = self.js()
        self.assertRegex(js, r"\b503\b")
        self.assertRegex(js, r"\b409\b")

    def test_js_has_no_inner_html(self) -> None:
        self.assertNotIn("innerHTML", self.js())


class ImageCssTests(ImageUiTestCase):
    def test_generate_button_touch_target(self) -> None:
        rules = parse_css(self.css())
        js = self.js()
        matches = decls_for(rules, lambda s: "generate-photo-button" in s)
        self.assertTrue(matches, "expected CSS for .generate-photo-button")
        heights = []
        uses_button_class = "button generate-photo-button" in js or "generate-photo-button button" in js
        for d in matches:
            for prop in ("min-height", "height"):
                value = px(d.get(prop))
                if value is not None:
                    heights.append(value)
        if uses_button_class:
            base = decls_for(rules, lambda s: s == ".button")
            heights += [px(d.get("min-height")) for d in base if "min-height" in d]
        heights = [h for h in heights if h is not None]
        self.assertTrue(heights and max(heights) >= 44, "Generate photo button must be >= 44px tall")
        for h in heights:
            self.assertGreaterEqual(h, 44)

    def test_message_image_styles(self) -> None:
        rules = parse_css(self.css())
        matches = decls_for(rules, lambda s: "message-image" in s)
        self.assertTrue(matches, "expected CSS for .message-image")
        merged: dict[str, str] = {}
        for d in matches:
            merged.update(d)
        self.assertEqual(merged.get("max-width"), "100%")
        self.assertEqual(merged.get("cursor"), "pointer")
        self.assertTrue(any(k.startswith("border-radius") for k in merged))

    def test_lightbox_styles(self) -> None:
        rules = parse_css(self.css())
        matches = decls_for(rules, lambda s: "image-lightbox" in s and "[hidden]" not in s)
        self.assertTrue(matches, "expected CSS for #image-lightbox")
        merged: dict[str, str] = {}
        for d in matches:
            merged.update(d)
        self.assertEqual(merged.get("position"), "fixed")

    def test_lightbox_close_touch_target(self) -> None:
        rules = parse_css(self.css())
        matches = decls_for(rules, lambda s: "lightbox-close-button" in s)
        self.assertTrue(matches, "expected CSS for #lightbox-close-button")
        heights = []
        for d in matches:
            for prop in ("min-height", "height", "min-width", "width"):
                value = px(d.get(prop))
                if value is not None:
                    heights.append(value)
        self.assertTrue(heights and max(heights) >= 44)


if __name__ == "__main__":
    unittest.main()
