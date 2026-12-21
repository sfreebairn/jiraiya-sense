"""TDD tests for spec 12: character reference portraits + global player character.

Spec: docs/specs/12-portraits-and-player-profile.md
Issues: #25 (reference portraits, IP-Adapter consistency), #27 (global player character)

Stdlib unittest only. Ollama and ComfyUI are faked. No python-multipart: uploads
use a raw image body or JSON base64.
"""

from __future__ import annotations

import base64
import inspect
import json
import re
import sqlite3
import unittest
from pathlib import Path
from typing import Any

import httpx

from tests.test_local_image_generation import (
    CHECKPOINT,
    COMFY_URL,
    PNG_BYTES,
    FakeComfyClient,
    FakeComfyServer,
    ImageApiTestCase,
    ImageUiTestCase,
    make_comfy_client,
)
from app.images import comfyui as comfyui_module

REPO_ROOT = Path(__file__).resolve().parent.parent
SETUP_PS1 = REPO_ROOT / "scripts" / "setup.ps1"

JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"fake-jpeg-data"
WEBP_BYTES = b"RIFF" + b"\x24\x00\x00\x00" + b"WEBP" + b"fake-webp-data"
TEXT_BYTES = b"this is not an image at all"
SAFE_PNG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.png$")

PLAYER = {
    "name": "Sean",
    "role": "Traveler",
    "appearance": "short brown hair, grey hoodie, friendly smile",
    "notes": "The player character.",
}


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


class PortraitComfyClient(FakeComfyClient):
    """FakeComfyClient plus the IP-Adapter methods from spec 12."""

    def __init__(self) -> None:
        super().__init__()
        self.ip_available = True
        self.availability_error: Exception | None = None
        self.upload_error: Exception | None = None
        self.uploads: list[str] = []

    def ip_adapter_available(self) -> bool:
        if self.availability_error is not None:
            raise self.availability_error
        return self.ip_available

    def upload_image(self, path) -> str:
        if self.upload_error is not None:
            raise self.upload_error
        self.uploads.append(str(path))
        return "uploaded_" + Path(path).name


def reference_images_of(call: dict) -> list:
    refs = call.get("reference_images")
    return list(refs) if refs else []


class PortraitApiTestCase(ImageApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        # Swap in the IP-Adapter aware fake before requests are made.
        self.comfy = PortraitComfyClient()
        self.app.state.comfyui_client = self.comfy
        self.bram = self.store.list_characters(self.story.id)[0]

    # -- helpers -----------------------------------------------------------

    def portrait_url(self, character_id=None, story_id=None) -> str:
        story_id = self.story.id if story_id is None else story_id
        character_id = self.bram.id if character_id is None else character_id
        return f"/api/stories/{story_id}/characters/{character_id}/portrait"

    def stored_reference(self, character_id=None) -> str | None:
        character_id = self.bram.id if character_id is None else character_id
        for character in self.store.list_characters(self.story.id):
            if character.id == character_id:
                return character.reference_image_path
        raise AssertionError("character missing")

    def give_portrait(self, character_id=None, filename="portrait_ref_bram.png") -> str:
        character_id = self.bram.id if character_id is None else character_id
        self.images_dir.mkdir(parents=True, exist_ok=True)
        (self.images_dir / filename).write_bytes(PNG_BYTES)
        self.store.update_character(character_id, reference_image_path=filename)
        return filename

    def upload(self, url, data: bytes, content_type: str):
        return self.client.post(url, content=data, headers={"Content-Type": content_type})

    def save_player(self, **changes):
        body = dict(PLAYER)
        body.update(changes)
        return self.client.put("/api/player-profile", json=body)

    def player_reference(self) -> str | None:
        response = self.client.get("/api/player-profile")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["player_profile"]["reference_image_path"]


# --------------------------------------------------------------------------
# A2 generate character portrait
# --------------------------------------------------------------------------


class GenerateCharacterPortraitTests(PortraitApiTestCase):
    def test_generates_portrait_and_saves_reference(self):
        response = self.client.post(self.portrait_url())
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        filename = data["character"]["reference_image_path"]
        self.assertIsInstance(filename, str)
        self.assertRegex(filename, SAFE_PNG)
        self.assertEqual(data["reference_image_url"], f"/api/images/{filename}")
        self.assertEqual(self.stored_reference(), filename)
        self.assertEqual((self.images_dir / filename).read_bytes(), PNG_BYTES)
        served = self.client.get(data["reference_image_url"])
        self.assertEqual(served.status_code, 200)
        self.assertEqual(served.content, PNG_BYTES)

    def test_prompt_uses_appearance_and_story_style(self):
        self.client.post(self.portrait_url())
        self.assertEqual(len(self.comfy.generate_calls), 1)
        prompt = self.comfy.generate_calls[0]["positive_prompt"].lower()
        self.assertIn("yellow raincoat", prompt)
        self.assertIn("portrait", prompt)
        self.assertIn("watercolor", prompt)
        self.assertEqual(self.ollama.chat_calls, [], "portrait prompts must not call Ollama")

    def test_empty_appearance_falls_back_to_name_and_notes(self):
        ghost = self.store.add_character(self.story.id, "Ghost", appearance="", notes="pale hooded figure")
        self.client.post(self.portrait_url(ghost.id))
        self.assertTrue(self.comfy.generate_calls)
        prompt = self.comfy.generate_calls[0]["positive_prompt"].lower()
        self.assertIn("ghost", prompt)
        self.assertIn("pale hooded figure", prompt)

    def test_uses_vram_handoff(self):
        self.client.post(self.portrait_url())
        self.assertTrue(self.ollama.unload_calls, "Ollama should be unloaded before ComfyUI renders")

    def test_unknown_character_or_story_404(self):
        self.assertEqual(self.client.post(self.portrait_url(character_id=9999)).status_code, 404)
        self.assertEqual(self.client.post(self.portrait_url(story_id=9999)).status_code, 404)
        other = self.store.create_story("Other")
        self.assertEqual(
            self.client.post(self.portrait_url(story_id=other.id)).status_code, 404
        )

    def test_comfyui_unreachable_503(self):
        self.comfy.generate_error = comfyui_module.ComfyUIConnectionError("refused")
        response = self.client.post(self.portrait_url())
        self.assertEqual(response.status_code, 503, response.text)
        self.assertIsNone(self.stored_reference())


# --------------------------------------------------------------------------
# A3 upload character portrait
# --------------------------------------------------------------------------


class UploadCharacterPortraitTests(PortraitApiTestCase):
    def url(self):
        return self.portrait_url() + "/upload"

    def test_raw_png_upload(self):
        response = self.upload(self.url(), PNG_BYTES, "image/png")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        filename = data["character"]["reference_image_path"]
        self.assertRegex(filename, SAFE_PNG)
        self.assertEqual((self.images_dir / filename).read_bytes(), PNG_BYTES)
        self.assertEqual(self.stored_reference(), filename)
        self.assertEqual(data["reference_image_url"], f"/api/images/{filename}")

    def test_json_base64_png_upload(self):
        response = self.client.post(
            self.url(), json={"image_base64": base64.b64encode(PNG_BYTES).decode("ascii")}
        )
        self.assertEqual(response.status_code, 200, response.text)
        filename = response.json()["character"]["reference_image_path"]
        self.assertEqual((self.images_dir / filename).read_bytes(), PNG_BYTES)

    def test_json_data_url_upload(self):
        data_url = "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode("ascii")
        response = self.client.post(self.url(), json={"image_base64": data_url})
        self.assertEqual(response.status_code, 200, response.text)

    def test_non_image_rejected_415(self):
        for content_type in ("image/png", "application/octet-stream"):
            response = self.upload(self.url(), TEXT_BYTES, content_type)
            self.assertEqual(response.status_code, 415, response.text)
        self.assertIsNone(self.stored_reference())

    def test_empty_body_rejected(self):
        response = self.upload(self.url(), b"", "image/png")
        self.assertIn(response.status_code, (400, 415), response.text)

    def test_invalid_base64_rejected_400(self):
        response = self.client.post(self.url(), json={"image_base64": "!!!not base64!!!"})
        self.assertEqual(response.status_code, 400, response.text)

    def test_too_large_rejected_413(self):
        big = b"\x89PNG\r\n\x1a\n" + b"0" * (10 * 1024 * 1024)
        response = self.upload(self.url(), big, "image/png")
        self.assertEqual(response.status_code, 413, response.text)
        self.assertIsNone(self.stored_reference())

    def test_unknown_character_404(self):
        response = self.upload(self.portrait_url(character_id=9999) + "/upload", PNG_BYTES, "image/png")
        self.assertEqual(response.status_code, 404, response.text)


# --------------------------------------------------------------------------
# A4 remove portrait, shared files
# --------------------------------------------------------------------------


class RemoveCharacterPortraitTests(PortraitApiTestCase):
    def test_remove_clears_reference(self):
        self.give_portrait()
        response = self.client.delete(self.portrait_url())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(response.json()["character"]["reference_image_path"])
        self.assertIsNone(self.stored_reference())

    def test_remove_unknown_character_404(self):
        self.assertEqual(self.client.delete(self.portrait_url(character_id=9999)).status_code, 404)

    def test_remove_keeps_file_shared_with_player_profile(self):
        self.assertEqual(self.save_player().status_code, 200)
        upload = self.upload("/api/player-profile/portrait/upload", PNG_BYTES, "image/png")
        self.assertEqual(upload.status_code, 200, upload.text)
        shared = self.player_reference()
        self.store.update_character(self.bram.id, reference_image_path=shared)

        response = self.client.delete(self.portrait_url())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(self.stored_reference())
        self.assertEqual(self.player_reference(), shared)
        self.assertEqual(self.client.get(f"/api/images/{shared}").status_code, 200)

    def test_remove_keeps_file_shared_with_other_character(self):
        shared = self.give_portrait()
        twin = self.store.add_character(self.story.id, "Bram Twin", reference_image_path=shared)
        self.assertEqual(self.client.delete(self.portrait_url()).status_code, 200)
        self.assertEqual(self.stored_reference(twin.id), shared)
        self.assertTrue((self.images_dir / shared).is_file())


# --------------------------------------------------------------------------
# A7 ComfyUI client IP-Adapter support
# --------------------------------------------------------------------------


class IpAdapterServer(FakeComfyServer):
    def __init__(self) -> None:
        super().__init__()
        self.ip_nodes = True
        self.object_info_status = 200
        self.upload_status = 200
        self.uploaded: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in ("/object_info", "/object_info/IPAdapterUnifiedLoader", "/object_info/IPAdapterAdvanced"):
            self.requests.append(request)
            if self.offline:
                raise httpx.ConnectError("connection refused", request=request)
            if self.object_info_status != 200:
                return httpx.Response(self.object_info_status, json={"error": "boom"})
            nodes: dict[str, Any] = {"CheckpointLoaderSimple": {}, "KSampler": {}}
            if self.ip_nodes:
                nodes["IPAdapterUnifiedLoader"] = {}
                nodes["IPAdapterAdvanced"] = {}
                nodes["IPAdapterApply"] = {}
            if path == "/object_info":
                return httpx.Response(200, json=nodes)
            name = path.rsplit("/", 1)[1]
            return httpx.Response(200, json={name: nodes[name]} if name in nodes else {})
        if path == "/upload/image" and request.method == "POST":
            self.requests.append(request)
            self.uploaded.append(request)
            if self.upload_status != 200:
                return httpx.Response(self.upload_status, json={"error": "nope"})
            return httpx.Response(200, json={"name": "uploaded_portrait.png", "subfolder": "", "type": "input"})
        return super().__call__(request)


def nodes_of_type(workflow: dict, class_type: str) -> dict:
    return {nid: node for nid, node in workflow.items() if node.get("class_type") == class_type}


class ComfyUIIpAdapterClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = IpAdapterServer()
        self.client = make_comfy_client(self.server)

    def require(self, name):
        method = getattr(self.client, name, None)
        self.assertTrue(callable(method), f"ComfyUIClient.{name} is missing")
        return method

    def test_available_when_nodes_present(self):
        self.assertIs(self.require("ip_adapter_available")(), True)

    def test_unavailable_when_nodes_missing(self):
        self.server.ip_nodes = False
        self.assertIs(self.require("ip_adapter_available")(), False)

    def test_unavailable_on_error_or_offline(self):
        check = self.require("ip_adapter_available")
        self.server.object_info_status = 500
        self.assertIs(check(), False)
        self.server.object_info_status = 200
        self.server.offline = True
        self.assertIs(check(), False)

    def test_upload_image_posts_multipart(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "portrait_ref_bram.png"
            path.write_bytes(PNG_BYTES)
            name = self.require("upload_image")(path)
        self.assertEqual(name, "uploaded_portrait.png")
        self.assertEqual(len(self.server.uploaded), 1)
        request = self.server.uploaded[0]
        self.assertIn("multipart/form-data", request.headers.get("content-type", ""))
        self.assertIn(PNG_BYTES, request.content)

    def build(self, refs):
        return self.require("build_ipadapter_workflow")(
            "a scene", "blurry", CHECKPOINT, refs, width=768, height=768, steps=20, cfg=7.0, seed=1
        )

    def test_ipadapter_workflow_links(self):
        workflow = self.build(["uploaded_portrait.png"])
        loaders = nodes_of_type(workflow, "IPAdapterUnifiedLoader")
        applies = nodes_of_type(workflow, "IPAdapterAdvanced")
        loads = nodes_of_type(workflow, "LoadImage")
        self.assertEqual(len(loaders), 1)
        self.assertEqual(len(applies), 1)
        self.assertEqual(len(loads), 1)
        loader_id = next(iter(loaders))
        apply_id = next(iter(applies))
        load_id = next(iter(loads))
        self.assertEqual(loaders[loader_id]["inputs"]["model"], ["1", 0])
        self.assertEqual(applies[apply_id]["inputs"]["ipadapter"], [loader_id, 1])
        self.assertEqual(applies[apply_id]["inputs"]["model"], [loader_id, 0])
        self.assertEqual(applies[apply_id]["inputs"]["image"], [load_id, 0])
        self.assertEqual(loads[load_id]["inputs"]["image"], "uploaded_portrait.png")
        self.assertEqual(workflow["5"]["class_type"], "KSampler")
        self.assertEqual(workflow["5"]["inputs"]["model"], [apply_id, 0])
        # text conditioning stays as in the plain workflow
        self.assertEqual(workflow["2"]["inputs"]["text"], "a scene")

    def test_ipadapter_workflow_chains_multiple_references(self):
        workflow = self.build(["one.png", "two.png"])
        applies = nodes_of_type(workflow, "IPAdapterAdvanced")
        self.assertEqual(len(applies), 2)
        self.assertEqual(len(nodes_of_type(workflow, "LoadImage")), 2)
        model_input = workflow["5"]["inputs"]["model"]
        self.assertIn(model_input[0], applies)
        previous = applies[model_input[0]]["inputs"]["model"]
        self.assertIn(previous[0], applies)
        self.assertNotEqual(previous[0], model_input[0])
        # Multi-character scenes assign distinct spatial attention masks so
        # portraits do not blend into a single mashed-up face.
        masks = [node["inputs"].get("attn_mask") for node in applies.values()]
        self.assertTrue(all(isinstance(mask, list) for mask in masks))
        self.assertNotEqual(masks[0], masks[1])
        self.assertTrue(nodes_of_type(workflow, "SolidMask"))
        self.assertTrue(nodes_of_type(workflow, "FeatherMask"))
        self.assertTrue(nodes_of_type(workflow, "MaskComposite"))
        for node in applies.values():
            self.assertGreater(node["inputs"]["start_at"], 0.0)
            self.assertLessEqual(node["inputs"]["weight"], 0.65)

    def test_generate_image_uses_ipadapter_workflow_for_references(self):
        generate = self.client.generate_image
        self.assertIn("reference_images", inspect.signature(generate).parameters)
        generate("a scene", "blurry", CHECKPOINT, reference_images=["uploaded_portrait.png"])
        workflow = self.server.submitted[-1]["prompt"]
        self.assertTrue(nodes_of_type(workflow, "IPAdapterAdvanced"))

    def test_generate_image_plain_workflow_without_references(self):
        self.client.generate_image("a scene", "blurry", CHECKPOINT)
        workflow = self.server.submitted[-1]["prompt"]
        self.assertFalse(nodes_of_type(workflow, "IPAdapterAdvanced"))
        self.assertEqual(workflow["5"]["inputs"]["model"], ["1", 0])


# --------------------------------------------------------------------------
# A7 scene generation with portraits
# --------------------------------------------------------------------------


class SceneIpAdapterTests(PortraitApiTestCase):
    def test_scene_uses_portrait_of_active_character(self):
        filename = self.give_portrait()
        response = self.generate()
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(len(self.comfy.uploads), 1)
        self.assertTrue(self.comfy.uploads[0].endswith(filename))
        refs = reference_images_of(self.comfy.generate_calls[-1])
        self.assertEqual(refs, ["uploaded_" + filename])
        self.assertTrue(data["ip_adapter_used"])
        self.assertEqual(data["ip_adapter_status"], "used")
        self.assertEqual(data["reference_characters"], ["Old Bram"])
        self.assertEqual(data["skipped_reference_characters"], [])
        self.assertEqual(data["message"]["image_references"], "Old Bram")

    def test_fallback_when_ip_adapter_unavailable_reports_and_logs(self):
        self.give_portrait()
        self.comfy.ip_available = False
        with self.assertLogs("app.routes.images", level="WARNING") as logs:
            response = self.generate()
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertFalse(data["ip_adapter_used"])
        self.assertEqual(data["ip_adapter_status"], "unavailable")
        self.assertEqual(data["reference_characters"], [])
        self.assertEqual(data["skipped_reference_characters"], ["Old Bram"])
        self.assertNotIn("image_references", data["message"])
        joined = "\n".join(logs.output).lower()
        self.assertIn("old bram", joined)
        self.assertIn("ip-adapter", joined)

    def test_second_person_scene_includes_player_portrait(self):
        self.give_portrait()
        player = self.store.add_character(
            self.story.id,
            "Sean Mercer",
            appearance="short brown hair, grey hoodie",
            role="Player",
        )
        player_file = self.give_portrait(player.id, "portrait_ref_sean.png")
        msg = self.store.append_message(
            self.story.id,
            "assistant",
            "Old Bram nods at you across the misty pier.",
        )
        response = self.client.post(f"/api/stories/{self.story.id}/messages/{msg.id}/image")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["reference_characters"], ["Old Bram", "Sean Mercer"])
        refs = reference_images_of(self.comfy.generate_calls[-1])
        self.assertIn("uploaded_" + player_file, refs)

    def test_first_name_matches_multi_word_character_portrait(self):
        elena = self.store.add_character(
            self.story.id,
            "Elena Vance",
            appearance="dark bob hair, leather jacket",
        )
        elena_file = self.give_portrait(elena.id, "portrait_ref_elena.png")
        msg = self.store.append_message(
            self.story.id,
            "assistant",
            "Elena steps out of the rain and lowers her umbrella.",
        )
        response = self.client.post(f"/api/stories/{self.story.id}/messages/{msg.id}/image")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["reference_characters"], ["Elena Vance"])
        refs = reference_images_of(self.comfy.generate_calls[-1])
        self.assertEqual(refs, ["uploaded_" + elena_file])

    def test_offscreen_rumor_character_excluded_by_visible_characters_and_prompt(self):
        elena = self.store.add_character(
            self.story.id, "Elara", appearance="long silver hair, blue eyes, mystical robes"
        )
        drago = self.store.add_character(
            self.story.id, "Drago Darkheart", appearance="dark wizard, black cloak"
        )
        orsimer = self.store.add_character(
            self.story.id, "Orsimer", appearance="muscular bald man, traveling clothes", role="Player"
        )
        elena_file = self.give_portrait(elena.id, "portrait_ref_elara.png")
        drago_file = self.give_portrait(drago.id, "portrait_ref_drago.png")
        orsimer_file = self.give_portrait(orsimer.id, "portrait_ref_orsimer.png")
        msg = self.store.append_message(
            self.story.id,
            "assistant",
            "Standing outside your cottage door is Elara. Whispers reach your ears of a dark wizard named Drago Darkheart.",
        )
        self.ollama.reply = json.dumps(
            {
                "positive_prompt": "watercolor style, medium close up shot, Elara with silver hair facing Orsimer at a cottage doorway",
                "negative_prompt": "blurry",
                "visible_characters": ["Elara", "Orsimer"],
            }
        )
        response = self.client.post(f"/api/stories/{self.story.id}/messages/{msg.id}/image")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["reference_characters"], ["Elara", "Orsimer"])
        refs = reference_images_of(self.comfy.generate_calls[-1])
        self.assertIn("uploaded_" + elena_file, refs)
        self.assertIn("uploaded_" + orsimer_file, refs)
        self.assertNotIn("uploaded_" + drago_file, refs)
        prompt_lower = data["positive_prompt"].lower()
        self.assertIn("two people, medium wide shot", prompt_lower)
        self.assertNotIn("three people", prompt_lower)
        self.assertNotIn("close up", prompt_lower)
        # Player character is tagged as "you" in the Ollama request.
        self.assertIn('Orsimer (the player character, "you")', self.ollama.prompt_text())

    def test_images_health_reports_ip_adapter_availability(self):
        self.comfy.ip_available = True
        self.assertIs(self.client.get("/api/images/health").json()["ip_adapter_available"], True)
        self.comfy.ip_available = False
        self.assertIs(self.client.get("/api/images/health").json()["ip_adapter_available"], False)

    def test_no_portrait_uses_text_only_workflow(self):
        response = self.generate()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.comfy.uploads, [])
        self.assertEqual(reference_images_of(self.comfy.generate_calls[-1]), [])

    def test_absent_character_portrait_not_used(self):
        mira = self.store.add_character(self.story.id, "Mira", appearance="red hair")
        self.give_portrait(mira.id, "portrait_ref_mira.png")
        response = self.generate()  # scene: "Old Bram waves from the pier..."
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.comfy.uploads, [])
        self.assertEqual(reference_images_of(self.comfy.generate_calls[-1]), [])

    def test_missing_portrait_file_ignored(self):
        self.store.update_character(self.bram.id, reference_image_path="portrait_gone.png")
        response = self.generate()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(reference_images_of(self.comfy.generate_calls[-1]), [])

    def test_fallback_when_ip_adapter_not_installed(self):
        self.give_portrait()
        self.comfy.ip_available = False
        response = self.generate()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(reference_images_of(self.comfy.generate_calls[-1]), [])

    def test_fallback_when_availability_check_fails(self):
        self.give_portrait()
        self.comfy.availability_error = comfyui_module.ComfyUIError("bad object_info")
        response = self.generate()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(reference_images_of(self.comfy.generate_calls[-1]), [])

    def test_fallback_when_upload_fails(self):
        self.give_portrait()
        self.comfy.upload_error = comfyui_module.ComfyUIError("upload failed")
        response = self.generate()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(reference_images_of(self.comfy.generate_calls[-1]), [])

    def test_client_without_ip_adapter_methods_still_generates(self):
        self.give_portrait()
        plain = FakeComfyClient()
        self.app.state.comfyui_client = plain
        response = self.generate()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(plain.generate_calls), 1)


# --------------------------------------------------------------------------
# A8 installer
# --------------------------------------------------------------------------


class SetupIpAdapterTests(unittest.TestCase):
    def script(self) -> str:
        return SETUP_PS1.read_text(encoding="utf-8-sig")

    def test_installs_ipadapter_node(self):
        self.assertIn("ComfyUI_IPAdapter_plus", self.script())
        self.assertIn("custom_nodes", self.script())

    def test_downloads_sdxl_ipadapter_model(self):
        script = self.script()
        self.assertIn("ip-adapter-plus_sdxl_vit-h.safetensors", script)
        self.assertRegex(script, r"models\\ipadapter")

    def test_downloads_clip_vision_model(self):
        script = self.script()
        self.assertIn("CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors", script)
        self.assertRegex(script, r"models\\clip_vision")

    def test_skip_switch(self):
        self.assertRegex(self.script(), r"\[switch\]\s*\$SkipIpAdapter")

    def test_uses_resume_safe_downloader(self):
        script = self.script()
        index = script.find("ip-adapter-plus_sdxl_vit-h")
        self.assertNotEqual(index, -1)
        self.assertIn("Save-RemoteFile", script[max(0, index - 3000) : index + 3000])


# --------------------------------------------------------------------------
# B2 global player profile API
# --------------------------------------------------------------------------


class PlayerProfileApiTests(PortraitApiTestCase):
    def test_default_profile_when_unset(self):
        response = self.client.get("/api/player-profile")
        self.assertEqual(response.status_code, 200, response.text)
        profile = response.json()["player_profile"]
        self.assertEqual(profile["name"], "")
        self.assertEqual(profile["role"], "Player")
        self.assertEqual(profile["appearance"], "")
        self.assertEqual(profile["notes"], "")
        self.assertIsNone(profile["reference_image_path"])

    def test_save_and_load_profile(self):
        response = self.save_player()
        self.assertEqual(response.status_code, 200, response.text)
        profile = self.client.get("/api/player-profile").json()["player_profile"]
        for key, value in PLAYER.items():
            self.assertEqual(profile[key], value, key)

    def test_table_has_single_row(self):
        self.save_player()
        self.save_player(name="Sean B")
        connection = sqlite3.connect(self.db_path)
        try:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'player_profile'"
            ).fetchone()
            self.assertIsNotNone(exists, "player_profile table is missing")
            rows = connection.execute("SELECT id, name FROM player_profile").fetchall()
        finally:
            connection.close()
        self.assertEqual(rows, [(1, "Sean B")])

    def test_partial_update_keeps_other_fields(self):
        self.save_player()
        response = self.client.put("/api/player-profile", json={"appearance": "black coat"})
        self.assertEqual(response.status_code, 200, response.text)
        profile = self.client.get("/api/player-profile").json()["player_profile"]
        self.assertEqual(profile["appearance"], "black coat")
        self.assertEqual(profile["name"], "Sean")
        self.assertEqual(profile["role"], "Traveler")

    def test_blank_role_defaults_to_player(self):
        self.save_player(role="")
        response = self.client.get("/api/player-profile")
        self.assertEqual(response.status_code, 200, response.text)
        profile = response.json()["player_profile"]
        self.assertEqual(profile["role"], "Player")

    def test_generate_profile_portrait(self):
        self.save_player()
        response = self.client.post("/api/player-profile/portrait")
        self.assertEqual(response.status_code, 200, response.text)
        filename = self.player_reference()
        self.assertRegex(filename or "", SAFE_PNG)
        self.assertEqual((self.images_dir / filename).read_bytes(), PNG_BYTES)
        prompt = self.comfy.generate_calls[-1]["positive_prompt"].lower()
        self.assertIn("grey hoodie", prompt)
        self.assertTrue(self.ollama.unload_calls)

    def test_upload_profile_portrait(self):
        self.save_player()
        response = self.upload("/api/player-profile/portrait/upload", PNG_BYTES, "image/png")
        self.assertEqual(response.status_code, 200, response.text)
        filename = self.player_reference()
        self.assertEqual((self.images_dir / filename).read_bytes(), PNG_BYTES)
        self.assertEqual(self.client.get(f"/api/images/{filename}").status_code, 200)

    def test_upload_profile_portrait_rejects_non_image(self):
        response = self.upload("/api/player-profile/portrait/upload", TEXT_BYTES, "image/png")
        self.assertEqual(response.status_code, 415, response.text)

    def test_remove_profile_portrait(self):
        self.save_player()
        self.upload("/api/player-profile/portrait/upload", PNG_BYTES, "image/png")
        response = self.client.delete("/api/player-profile/portrait")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(self.player_reference())


# --------------------------------------------------------------------------
# B3 copy into new stories
# --------------------------------------------------------------------------


class PlayerCopyTests(PortraitApiTestCase):
    def create_manual(self, **body):
        payload = {"title": "Manual Story"}
        payload.update(body)
        response = self.client.post("/api/stories", json=payload)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["story"]["id"]

    def create_surprise(self):
        self.ollama.reply = json.dumps(
            {
                "title": "Surprise Story",
                "setup_prompt": "A foggy harbour.",
                "story_memory": "",
                "visual_style": "anime",
                "characters": [{"name": "Old Bram", "notes": "sailor", "appearance": "yellow raincoat"}],
                "opening_message": "The fog rolls in.",
            }
        )
        response = self.client.post("/api/stories/surprise", json={})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def names(self, story_id):
        return [c.name for c in self.store.list_characters(story_id)]

    def player_copy(self, story_id):
        matches = [c for c in self.store.list_characters(story_id) if c.name == "Sean"]
        self.assertEqual(len(matches), 1, self.names(story_id))
        return matches[0]

    def test_manual_story_gets_player_copy(self):
        self.save_player()
        story_id = self.create_manual()
        copy = self.player_copy(story_id)
        self.assertEqual(copy.appearance, PLAYER["appearance"])
        self.assertEqual(copy.notes, PLAYER["notes"])

    def test_manual_story_keeps_requested_characters(self):
        self.save_player()
        story_id = self.create_manual(characters=[{"name": "Mira", "appearance": "red hair"}])
        self.assertIn("Mira", self.names(story_id))
        self.assertIn("Sean", self.names(story_id))

    def test_surprise_story_gets_player_copy(self):
        self.save_player()
        data = self.create_surprise()
        story_id = data["story"]["id"]
        self.player_copy(story_id)
        self.assertIn("Old Bram", self.names(story_id))
        self.assertIn("Sean", [c["name"] for c in data["characters"]])

    def test_copy_includes_portrait(self):
        self.save_player()
        self.upload("/api/player-profile/portrait/upload", PNG_BYTES, "image/png")
        portrait = self.player_reference()
        story_id = self.create_manual()
        self.assertEqual(self.player_copy(story_id).reference_image_path, portrait)

    def test_blank_profile_adds_nothing(self):
        story_id = self.create_manual()
        self.assertEqual(self.names(story_id), [])
        data = self.create_surprise()
        self.assertEqual(self.names(data["story"]["id"]), ["Old Bram"])

    def test_no_duplicate_when_story_already_has_player_name(self):
        self.save_player()
        story_id = self.create_manual(characters=[{"name": "sean", "notes": "custom"}])
        names = [n.casefold() for n in self.names(story_id)]
        self.assertEqual(names.count("sean"), 1)

    def test_editing_copy_does_not_change_profile(self):
        self.save_player()
        story_id = self.create_manual()
        copy = self.player_copy(story_id)
        response = self.client.patch(
            f"/api/stories/{story_id}/characters/{copy.id}",
            json={"name": "Sean the Bold", "appearance": "armor"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        profile = self.client.get("/api/player-profile").json()["player_profile"]
        self.assertEqual(profile["name"], "Sean")
        self.assertEqual(profile["appearance"], PLAYER["appearance"])

    def test_editing_profile_does_not_change_existing_copies(self):
        self.save_player()
        first = self.create_manual()
        self.save_player(name="Sean Two", appearance="black coat")
        copy = self.player_copy(first)
        self.assertEqual(copy.appearance, PLAYER["appearance"])
        second = self.create_manual()
        self.assertIn("Sean Two", self.names(second))

    def test_removing_copy_portrait_keeps_profile_portrait(self):
        self.save_player()
        self.upload("/api/player-profile/portrait/upload", PNG_BYTES, "image/png")
        portrait = self.player_reference()
        story_id = self.create_manual()
        copy = self.player_copy(story_id)
        response = self.client.delete(f"/api/stories/{story_id}/characters/{copy.id}/portrait")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.player_reference(), portrait)
        self.assertEqual(self.client.get(f"/api/images/{portrait}").status_code, 200)
        self.assertIsNone(
            [c for c in self.store.list_characters(story_id) if c.id == copy.id][0].reference_image_path
        )


# --------------------------------------------------------------------------
# A6 / B4 frontend
# --------------------------------------------------------------------------


class PortraitFrontendTests(ImageUiTestCase):
    def test_character_cards_have_portrait_controls(self):
        js = self.js()
        self.assertIn("character-portrait", js)
        self.assertIn("character-generate-portrait-button", js)
        self.assertIn("character-upload-portrait-button", js)
        self.assertIn("character-remove-portrait-button", js)
        self.assertIn("Generate portrait", js)
        self.assertIn("Upload photo", js)
        self.assertIn("reference_image_path", js)

    def test_portrait_endpoints_used_by_frontend(self):
        js = self.js()
        self.assertIn("/portrait", js)
        self.assertIn("/portrait/upload", js)

    def test_player_profile_panel(self):
        html = self.html()
        self.assertIn('id="player-profile-button"', html)
        self.assertIn("Player Profile", html)
        self.assertIn('id="player-profile-panel"', html)
        self.assertIn("/api/player-profile", self.js())

    def test_portrait_styles(self):
        self.assertIn(".character-portrait", self.css())
        self.assertIn(".message-image-references", self.css())
        self.assertIn("message-image-references", self.js())
        self.assertIn("reference_characters", self.js())


if __name__ == "__main__":
    unittest.main()
