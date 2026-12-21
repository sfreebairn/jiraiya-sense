"""Failing TDD tests for spec 10: photo progress %, compact photos, multi-person framing.

Spec: docs/specs/10-image-progress-sizing-multiperson.md

- live progress % in the browser while a photo is generated
- inline chat photos are too large on PC screens; render 768x768 / 24 steps
- photos show one person even when the prompt mentions more

Stdlib unittest only; ComfyUI and Ollama are faked. New modules are imported
lazily so a missing implementation shows up as a test failure, not an import
error.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import json
import re
import shutil
import socket
import struct
import subprocess
import threading
import unittest
from pathlib import Path

import httpx

from app import prompts
from app.images import comfyui
from tests.test_local_image_generation import ImageApiTestCase

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "app" / "static"
START_PS1 = ROOT / "scripts" / "start.ps1"

IDLE = {
    "active": False,
    "story_id": None,
    "message_id": None,
    "stage": "idle",
    "step": 0,
    "total_steps": 0,
    "percent": 0,
}


def load_optional(testcase: unittest.TestCase, module_name: str):
    try:
        return importlib.import_module(module_name)
    except ImportError:
        testcase.fail(f"{module_name} is not implemented yet")


def require_attr(testcase: unittest.TestCase, obj, name: str):
    if not hasattr(obj, name):
        testcase.fail(f"{getattr(obj, '__name__', obj)}.{name} is not implemented yet")
    return getattr(obj, name)


# --------------------------------------------------------------------------
# 1. Live progress %
# --------------------------------------------------------------------------


class ImageProgressStateTests(unittest.TestCase):
    def progress(self):
        module = load_optional(self, "app.images.progress")
        return require_attr(self, module, "ImageProgress")()

    def test_idle_snapshot(self):
        self.assertEqual(self.progress().snapshot(), IDLE)

    def test_stage_percents(self):
        progress = self.progress()
        token = progress.begin(3, 7)
        snap = progress.snapshot()
        self.assertTrue(snap["active"])
        self.assertEqual((snap["story_id"], snap["message_id"], snap["stage"]), (3, 7, "prompting"))
        self.assertTrue(5 <= snap["percent"] <= 10, snap)
        progress.set_stage(token, "unloading")
        self.assertEqual(progress.snapshot()["percent"], 15)
        progress.set_stage(token, "rendering", total_steps=24)
        self.assertEqual(progress.snapshot()["percent"], 15)
        progress.set_render_step(token, 12, 24)
        snap = progress.snapshot()
        self.assertEqual(
            (snap["stage"], snap["step"], snap["total_steps"], snap["percent"]),
            ("rendering", 12, 24, 55),
        )
        progress.set_render_step(token, 24, 24)
        self.assertEqual(progress.snapshot()["percent"], 95)
        progress.set_stage(token, "saving")
        self.assertEqual(progress.snapshot()["percent"], 98)
        progress.finish(token)
        self.assertEqual(progress.snapshot(), IDLE)

    def test_second_job_cannot_take_over_or_reset_first(self):
        progress = self.progress()
        token = progress.begin(1, 1)
        self.assertIsNone(progress.begin(1, 2))
        progress.finish(None)
        self.assertTrue(progress.snapshot()["active"])
        progress.finish(object())
        self.assertTrue(progress.snapshot()["active"])
        progress.finish(token)
        self.assertEqual(progress.snapshot(), IDLE)


class ImageProgressApiTests(ImageApiTestCase):
    def progress(self):
        response = self.client.get("/api/images/progress")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_idle(self):
        self.assertEqual(self.progress(), IDLE)

    def test_stages_during_generation_and_reset_after(self):
        seen = {}
        original_chat = self.ollama.chat

        def chat(*args, **kwargs):
            seen["prompting"] = self.client.get("/api/images/progress").json()
            return original_chat(*args, **kwargs)

        self.ollama.chat = chat

        def on_generate():
            seen["rendering"] = self.client.get("/api/images/progress").json()
            callback = self.comfy.generate_calls[-1].get("progress_callback")
            seen["has_callback"] = callable(callback)
            if callable(callback):
                callback(12, 24)
                seen["mid"] = self.client.get("/api/images/progress").json()

        self.comfy.on_generate = on_generate
        response = self.generate()
        self.assertEqual(response.status_code, 200, response.text)

        self.assertEqual(seen["prompting"].get("stage"), "prompting")
        self.assertTrue(seen["prompting"].get("active"))
        self.assertEqual(seen["prompting"].get("message_id"), self.assistant_msg.id)
        self.assertEqual(seen["prompting"].get("story_id"), self.story.id)
        self.assertEqual(seen["rendering"].get("stage"), "rendering")
        self.assertTrue(seen["has_callback"], "route should pass progress_callback to ComfyUI")
        self.assertEqual(seen["mid"]["percent"], 55)
        self.assertEqual((seen["mid"]["step"], seen["mid"]["total_steps"]), (12, 24))
        self.assertEqual(self.progress(), IDLE)

    def test_reset_to_idle_after_failure(self):
        self.progress()  # endpoint must exist
        self.comfy.generate_error = comfyui.ComfyUIError("boom")
        response = self.generate()
        self.assertEqual(response.status_code, 502)
        self.assertEqual(self.progress(), IDLE)

    def test_progress_route_does_not_shadow_image_serving(self):
        self.progress()
        self.assertEqual(self.client.get("/api/images/missing.png").status_code, 404)


class ParseProgressMessageTests(unittest.TestCase):
    def parse(self, message):
        module = load_optional(self, "app.images.comfy_ws")
        return require_attr(self, module, "parse_progress_message")(message)

    def test_progress_event(self):
        msg = json.dumps({"type": "progress", "data": {"value": 3, "max": 24, "prompt_id": "abc"}})
        self.assertEqual(self.parse(msg), (3, 24, "abc"))
        self.assertEqual(self.parse(msg.encode()), (3, 24, "abc"))
        self.assertEqual(
            self.parse({"type": "progress", "data": {"value": 5, "max": 24}}), (5, 24, None)
        )

    def test_other_messages_ignored(self):
        self.parse("{}")  # module must exist
        for msg in (
            json.dumps({"type": "status", "data": {}}),
            json.dumps({"type": "executing", "data": {"node": None}}),
            json.dumps({"type": "progress", "data": {"value": 1, "max": 0}}),
            json.dumps({"type": "progress", "data": {"value": "x", "max": 3}}),
            "not json",
            b"\x00\x01binary",
            "[1, 2]",
        ):
            self.assertIsNone(self.parse(msg), msg)


def _server_frame(opcode: int, payload: bytes) -> bytes:
    header = bytes([0x80 | opcode])
    if len(payload) < 126:
        header += bytes([len(payload)])
    elif len(payload) < 65536:
        header += bytes([126]) + struct.pack("!H", len(payload))
    else:
        header += bytes([127]) + struct.pack("!Q", len(payload))
    return header + payload


class FakeComfyWebSocketServer:
    """Tiny stdlib RFC 6455 server that sends ComfyUI-style frames."""

    def __init__(self, messages):
        self.messages = messages
        self.paths: list[str] = []
        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(1)
        self.port = self._sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        try:
            conn, _ = self._sock.accept()
        except OSError:
            return
        with conn:
            request = b""
            while b"\r\n\r\n" not in request:
                chunk = conn.recv(1024)
                if not chunk:
                    return
                request += chunk
            text = request.decode("latin-1")
            self.paths.append(text.split(" ")[1])
            match = re.search(r"Sec-WebSocket-Key: (\S+)", text)
            if match is None:
                return
            accept = base64.b64encode(
                hashlib.sha1((match.group(1) + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
            ).decode()
            conn.sendall(
                (
                    "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                    "Connection: Upgrade\r\nSec-WebSocket-Accept: " + accept + "\r\n\r\n"
                ).encode()
            )
            conn.sendall(_server_frame(0x2, b"\x00\x00preview"))  # binary preview
            conn.sendall(_server_frame(0x9, b"hi"))  # ping
            for message in self.messages:
                conn.sendall(_server_frame(0x1, json.dumps(message).encode()))
            try:
                conn.settimeout(5)
                while conn.recv(1024):
                    pass
            except OSError:
                pass

    def close(self):
        self._sock.close()


class WebSocketListenerTests(unittest.TestCase):
    def listener_class(self):
        module = load_optional(self, "app.images.comfy_ws")
        return require_attr(self, module, "ComfyProgressListener")

    def test_listener_receives_progress_events(self):
        listener_class = self.listener_class()
        server = FakeComfyWebSocketServer([
            {"type": "status", "data": {"status": {}}},
            {"type": "progress", "data": {"value": 1, "max": 24, "prompt_id": "p1"}},
            {"type": "progress", "data": {"value": 12, "max": 24, "prompt_id": "p1"}},
        ])
        self.addCleanup(server.close)
        events = []
        done = threading.Event()

        def on_progress(step, total, prompt_id):
            events.append((step, total, prompt_id))
            if len(events) == 2:
                done.set()

        listener = listener_class(f"http://127.0.0.1:{server.port}", "client-123", on_progress)
        listener.start()
        self.addCleanup(listener.stop)
        self.assertTrue(done.wait(5), events)
        self.assertEqual(events, [(1, 24, "p1"), (12, 24, "p1")])
        self.assertEqual(server.paths, ["/ws?clientId=client-123"])

    def test_listener_unreachable_is_silent(self):
        listener_class = self.listener_class()
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        listener = listener_class(f"http://127.0.0.1:{port}", "c", lambda *a: None)
        listener.start()  # must not raise
        listener.stop()  # must not raise


class _ComfyHttpServer(httpx.BaseTransport):
    def __init__(self):
        self.bodies = []

    def handle_request(self, request):
        if request.url.path == "/prompt":
            self.bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"prompt_id": "pid"}, request=request)
        if request.url.path.startswith("/history/"):
            return httpx.Response(
                200,
                json={"pid": {"outputs": {"7": {"images": [
                    {"filename": "a.png", "subfolder": "", "type": "output"}]}}}},
                request=request,
            )
        if request.url.path == "/view":
            return httpx.Response(200, content=b"PNG", request=request)
        return httpx.Response(404, request=request)


class GenerateImageProgressCallbackTests(unittest.TestCase):
    def test_generate_image_accepts_progress_callback(self):
        import inspect

        params = inspect.signature(comfyui.ComfyUIClient.generate_image).parameters
        self.assertIn("progress_callback", params)

    def test_custom_transport_skips_websocket_and_still_renders(self):
        import inspect

        params = inspect.signature(comfyui.ComfyUIClient.generate_image).parameters
        self.assertIn("progress_callback", params)
        transport = _ComfyHttpServer()
        # Port 9 is closed: if the client tried a WebSocket here it would fail,
        # but with a custom transport it must skip the WebSocket entirely.
        client = comfyui.ComfyUIClient("http://127.0.0.1:9", transport=transport, poll_interval=0.01)
        calls = []
        png = client.generate_image(
            "p", "n", checkpoint="c.safetensors",
            progress_callback=lambda step, total: calls.append((step, total)),
        )
        self.assertEqual(png, b"PNG")
        self.assertEqual(calls, [])

    def test_generate_without_callback_still_works(self):
        transport = _ComfyHttpServer()
        client = comfyui.ComfyUIClient("http://127.0.0.1:9", transport=transport, poll_interval=0.01)
        self.assertEqual(client.generate_image("p", "n", checkpoint="c.safetensors"), b"PNG")


class BrowserProgressUiTests(unittest.TestCase):
    def js(self):
        return (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    def test_js_polls_progress_endpoint(self):
        js = self.js()
        self.assertIn("/api/images/progress", js)
        for label in ("Writing prompt", "Rendering", "Saving"):
            self.assertIn(label, js)
        self.assertNotIn("innerHTML", js)

    def test_polling_stops_in_finally(self):
        js = self.js()
        self.assertIn("/api/images/progress", js)
        body = js[js.index("async function generatePhoto"):]
        finally_block = body[body.index("} finally {"):]
        self.assertRegex(finally_block[:300], r"stop\w*Progress\(\)")


# --------------------------------------------------------------------------
# 2. Size
# --------------------------------------------------------------------------


class ImageSizeTests(unittest.TestCase):
    def test_inline_photo_is_capped(self):
        css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
        block = re.search(r"\.message-image\s*\{([^}]*)\}", css).group(1)
        self.assertRegex(block, r"max-height:\s*360px")
        self.assertRegex(block, r"(?<!max-)width:\s*min\(100%,\s*340px\)")
        self.assertRegex(block, r"object-fit:\s*contain")
        self.assertRegex(block, r"max-width:\s*100%")

    def test_lightbox_still_full_size(self):
        css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
        block = re.search(r"#lightbox-image\s*\{([^}]*)\}", css).group(1)
        self.assertIn("100vw", block)

    def test_start_script_defaults_768_24(self):
        text = START_PS1.read_text(encoding="utf-8-sig")
        self.assertRegex(text, r'"COMFYUI_WIDTH"\s*=\s*"768"')
        self.assertRegex(text, r'"COMFYUI_HEIGHT"\s*=\s*"768"')
        self.assertRegex(text, r'"COMFYUI_STEPS"\s*=\s*"24"')
        self.assertRegex(text, r'"COMFYUI_CFG"\s*=\s*"5\.0"')
        self.assertRegex(text, r'"COMFYUI_SAMPLER"\s*=\s*"dpmpp_2m_sde"')
        self.assertRegex(text, r'"COMFYUI_SCHEDULER"\s*=\s*"karras"')

    @unittest.skipUnless(Path("/tmp/pwsh/pwsh").exists() or shutil.which("pwsh"), "pwsh not installed")
    def test_start_script_parses(self):
        pwsh = "/tmp/pwsh/pwsh" if Path("/tmp/pwsh/pwsh").exists() else shutil.which("pwsh")
        command = (
            "$e=$null; [System.Management.Automation.Language.Parser]::ParseFile('"
            + str(START_PS1).replace("'", "''")
            + "', [ref]$null, [ref]$e) | Out-Null; $e.Count"
        )
        result = subprocess.run(
            [pwsh, "-NoProfile", "-Command", command], capture_output=True, text=True, timeout=60
        )
        self.assertEqual(result.stdout.strip(), "0", result.stdout + result.stderr)


# --------------------------------------------------------------------------
# 3. Multi-person framing
# --------------------------------------------------------------------------


class _Story:
    def __init__(self, style="photorealistic"):
        self.style = style
        self.setup_prompt = ""
        self.story_memory = ""


class _Character:
    def __init__(self, name, appearance=""):
        self.name = name
        self.appearance = appearance


class _Message:
    def __init__(self, content):
        self.content = content
        self.role = "assistant"


BRAM = _Character("Old Bram", "weathered face, yellow raincoat")
MIRA = _Character("Mira", "red hair, green cloak")


class MultiPersonPromptTests(unittest.TestCase):
    def finalize(self, prompt, scene, characters, from_model=True, style="photorealistic"):
        return prompts.finalize_scene_prompt(
            prompt, _Story(style), characters, _Message(scene), from_model=from_model
        )

    def test_builder_instructs_headcount_and_wide_framing(self):
        target = _Message("Old Bram and Mira talk.")
        system = prompts.build_scene_image_prompt_messages(
            _Story(), [BRAM, MIRA], [target], target
        )[0]["content"]
        self.assertIn("two people, medium wide shot", system)
        self.assertIn("three people, wide shot", system)
        self.assertIn("relative position", system)

    def test_two_named_characters_get_headcount_after_style(self):
        prompt = self.finalize(
            "photorealistic photo, Old Bram in yellow raincoat, Mira with red hair, pier",
            "Old Bram hands the ledger to Mira.",
            [BRAM, MIRA],
        )
        self.assertTrue(prompt.startswith("photorealistic photo, two people, medium wide shot, "), prompt)

    def test_fallback_two_characters(self):
        scene = "Old Bram and Mira stand on the pier."
        prompt = self.finalize(scene, scene, [BRAM, MIRA], from_model=False)
        self.assertTrue(prompt.startswith("photorealistic photo, two people, medium wide shot, "), prompt)

    def test_prompt_mentioning_a_man_and_a_woman(self):
        prompt = self.finalize(
            "anime style illustration, a man and a woman dancing, ballroom",
            "They dance.",
            [],
            style="anime",
        )
        self.assertTrue(prompt.startswith("anime style illustration, two people, medium wide shot, "), prompt)

    def test_player_insert_with_character(self):
        prompt = self.finalize(
            "photorealistic photo, Mira smiling, tavern",
            "You sit across from Mira in the tavern.",
            [MIRA],
        )
        self.assertIn("two people, medium wide shot", prompt)

    def test_three_people_gets_wide_shot_without_duplicate_headcount(self):
        prompt = self.finalize(
            "photorealistic photo, three people at a table, tavern",
            "Three people sit at a table.",
            [],
        )
        self.assertEqual(prompt.count("three people"), 1)
        self.assertIn("wide shot", prompt)

    def test_existing_headcount_not_duplicated(self):
        original = "photorealistic photo, two people, wide shot, Old Bram, Mira, pier"
        prompt = self.finalize(original, "Old Bram and Mira stand on the pier.", [BRAM, MIRA])
        self.assertEqual(prompt, original)

    def test_solo_scene_unchanged(self):
        original = "photorealistic photo, Old Bram in yellow raincoat, pier"
        self.assertEqual(self.finalize(original, "Old Bram waves from the pier.", [BRAM, MIRA]), original)
        self.assertEqual(self.finalize(original, "Old Bram waves from the pier.", [BRAM]), original)

    def test_negative_prompt_extension(self):
        extend = require_attr(self, prompts, "multi_person_negative_prompt")
        negative = extend("blurry, text")
        for term in ("solo", "single person", "close-up", "headshot", "portrait"):
            self.assertIn(term, negative)
        self.assertEqual(extend(negative), negative)


class MultiPersonApiTests(ImageApiTestCase):
    def test_two_characters_in_scene(self):
        self.store.add_character(self.story.id, "Mira", appearance="red hair, green cloak")
        target = self.store.append_message(
            self.story.id, "assistant", "Old Bram hands the ledger to Mira on the pier."
        )
        self.ollama.reply = json.dumps({
            "positive_prompt": "watercolor, sailor in yellow raincoat, woman with red hair, pier",
            "negative_prompt": "blurry, text",
        })
        response = self.client.post(f"/api/stories/{self.story.id}/messages/{target.id}/image")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertTrue(
            data["positive_prompt"].startswith("watercolor, two people, medium wide shot, "),
            data["positive_prompt"],
        )
        for term in ("solo", "close-up", "portrait"):
            self.assertIn(term, data["negative_prompt"])
        self.assertEqual(self.comfy.generate_calls[-1]["negative_prompt"], data["negative_prompt"])

    def test_solo_scene_negative_unchanged(self):
        data = self.generate().json()
        self.assertEqual(data["negative_prompt"], "blurry, text, watermark")
        self.assertNotIn("two people", data["positive_prompt"])


if __name__ == "__main__":
    unittest.main()
