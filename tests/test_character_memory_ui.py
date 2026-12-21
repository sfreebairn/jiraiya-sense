"""Tests for character profile routes and the Story Memory & Characters UI.

Spec: docs/specs/05-character-memory-ui.md

Stdlib unittest only. Each test uses its own tempfile.TemporaryDirectory()
database and a fake Ollama client, so no network calls are made and the real
``data/`` folder is never touched.
"""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.storage import StoryStore

DEFAULT_MODEL = "default-model:latest"

CHARACTER_KEYS = {
    "id",
    "story_id",
    "name",
    "appearance",
    "notes",
    "reference_image_path",
    "created_at",
}


class FakeOllamaClient:
    """Stand-in for OllamaClient that records chat and chat_stream calls."""

    def __init__(self, reply: str = "The tavern door creaks open.") -> None:
        self.reply = reply
        self.chat_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []

    def list_models(self) -> list[str]:
        return [DEFAULT_MODEL]

    def chat(self, model, messages, options=None) -> str:
        self.chat_calls.append(
            {"model": model, "messages": [dict(m) for m in messages], "options": options}
        )
        return self.reply

    def chat_stream(self, model, messages, options=None):
        self.stream_calls.append(
            {"model": model, "messages": [dict(m) for m in messages], "options": options}
        )
        yield self.reply


class CharacterTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "nested" / "jiraiya_sense.db"
        self.store = StoryStore(self.db_path)
        self.fake = FakeOllamaClient()
        settings = Settings(ollama_model=DEFAULT_MODEL, db_path=str(self.db_path))
        self.app = create_app(
            settings=settings, ollama_client=self.fake, story_store=self.store
        )
        self.client = TestClient(self.app)

    def create_story(self, title: str = "Rainy Mountain Town", **fields: Any) -> dict:
        response = self.client.post("/api/stories", json={"title": title, **fields})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["story"]

    def add(self, story_id: int, name: str = "Eldric", **fields: Any) -> dict:
        response = self.client.post(
            f"/api/stories/{story_id}/characters", json={"name": name, **fields}
        )
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["character"]

    def list_characters(self, story_id: int) -> list[dict]:
        response = self.client.get(f"/api/stories/{story_id}/characters")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["characters"]


# ---------------------------------------------------------------------------
# GET /api/stories/{story_id}/characters
# ---------------------------------------------------------------------------


class ListCharactersRouteTests(CharacterTestCase):
    def test_empty_story_returns_empty_list(self) -> None:
        story = self.create_story()
        response = self.client.get(f"/api/stories/{story['id']}/characters")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"characters": []})

    def test_returns_characters_in_creation_order(self) -> None:
        story = self.create_story()
        first = self.store.add_character(story["id"], "Eldric", appearance="Grizzled")
        second = self.store.add_character(story["id"], "Mara", notes="Scout")
        characters = self.list_characters(story["id"])
        self.assertEqual([c["id"] for c in characters], [first.id, second.id])
        self.assertEqual([c["name"] for c in characters], ["Eldric", "Mara"])
        self.assertEqual(characters[0]["appearance"], "Grizzled")
        self.assertEqual(characters[1]["notes"], "Scout")
        self.assertEqual(set(characters[0]), CHARACTER_KEYS)

    def test_scoped_to_story(self) -> None:
        story_a = self.create_story("A")
        story_b = self.create_story("B")
        self.store.add_character(story_a["id"], "Only A")
        self.store.add_character(story_b["id"], "Only B")
        self.assertEqual(
            [c["name"] for c in self.list_characters(story_a["id"])], ["Only A"]
        )
        self.assertEqual(
            [c["name"] for c in self.list_characters(story_b["id"])], ["Only B"]
        )

    def test_missing_story_returns_404(self) -> None:
        response = self.client.get("/api/stories/999/characters")
        self.assertEqual(response.status_code, 404, response.text)
        self.assertIn("Story 999 not found", response.json()["detail"])


# ---------------------------------------------------------------------------
# POST /api/stories/{story_id}/characters
# ---------------------------------------------------------------------------


class CreateCharacterRouteTests(CharacterTestCase):
    def test_name_only_uses_defaults(self) -> None:
        story = self.create_story()
        response = self.client.post(
            f"/api/stories/{story['id']}/characters", json={"name": "Eldric"}
        )
        self.assertEqual(response.status_code, 201, response.text)
        data = response.json()
        self.assertEqual(set(data), {"character"})
        character = data["character"]
        self.assertEqual(set(character), CHARACTER_KEYS)
        self.assertEqual(character["story_id"], story["id"])
        self.assertEqual(character["name"], "Eldric")
        self.assertEqual(character["appearance"], "")
        self.assertEqual(character["notes"], "")
        self.assertIsNone(character["reference_image_path"])
        self.assertEqual(
            [c["id"] for c in self.list_characters(story["id"])], [character["id"]]
        )

    def test_all_fields_are_saved(self) -> None:
        story = self.create_story()
        character = self.add(
            story["id"],
            "Mara",
            appearance="Red-haired scout",
            notes="Loyal to the guild",
            reference_image_path="refs/mara.png",
        )
        self.assertEqual(character["name"], "Mara")
        self.assertEqual(character["appearance"], "Red-haired scout")
        self.assertEqual(character["notes"], "Loyal to the guild")
        self.assertEqual(character["reference_image_path"], "refs/mara.png")
        stored = self.store.list_characters(story["id"])
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0].notes, "Loyal to the guild")
        self.assertEqual(stored[0].reference_image_path, "refs/mara.png")

    def test_null_text_fields_default_to_empty(self) -> None:
        story = self.create_story()
        character = self.add(
            story["id"], "Ghost", appearance=None, notes=None, reference_image_path=None
        )
        self.assertEqual(character["appearance"], "")
        self.assertEqual(character["notes"], "")
        self.assertIsNone(character["reference_image_path"])

    def test_blank_name_returns_400(self) -> None:
        story = self.create_story()
        for name in ("", "   ", "\n\t"):
            with self.subTest(name=name):
                response = self.client.post(
                    f"/api/stories/{story['id']}/characters", json={"name": name}
                )
                self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(self.store.list_characters(story["id"]), [])

    def test_missing_story_returns_404(self) -> None:
        response = self.client.post(
            "/api/stories/999/characters", json={"name": "Eldric"}
        )
        self.assertEqual(response.status_code, 404, response.text)
        self.assertIn("Story 999 not found", response.json()["detail"])

    def test_created_character_appears_in_get_story(self) -> None:
        story = self.create_story()
        self.add(story["id"], "Eldric")
        data = self.client.get(f"/api/stories/{story['id']}").json()
        self.assertEqual([c["name"] for c in data["characters"]], ["Eldric"])


# ---------------------------------------------------------------------------
# PATCH /api/stories/{story_id}/characters/{character_id}
# ---------------------------------------------------------------------------


class UpdateCharacterRouteTests(CharacterTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.story = self.create_story()
        self.character = self.add(
            self.story["id"],
            "Eldric",
            appearance="Grizzled innkeeper",
            notes="Knows every rumor",
            reference_image_path="refs/eldric.png",
        )
        self.url = f"/api/stories/{self.story['id']}/characters/{self.character['id']}"

    def test_partial_update_changes_only_given_fields(self) -> None:
        response = self.client.patch(self.url, json={"appearance": "Clean-shaven"})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(set(data), {"character"})
        updated = data["character"]
        self.assertEqual(set(updated), CHARACTER_KEYS)
        self.assertEqual(updated["id"], self.character["id"])
        self.assertEqual(updated["name"], "Eldric")
        self.assertEqual(updated["appearance"], "Clean-shaven")
        self.assertEqual(updated["notes"], "Knows every rumor")
        self.assertEqual(updated["reference_image_path"], "refs/eldric.png")

    def test_update_name_and_notes(self) -> None:
        response = self.client.patch(
            self.url, json={"name": "Eldric the Elder", "notes": "Retired adventurer"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        updated = response.json()["character"]
        self.assertEqual(updated["name"], "Eldric the Elder")
        self.assertEqual(updated["notes"], "Retired adventurer")
        self.assertEqual(updated["appearance"], "Grizzled innkeeper")
        stored = self.store.list_characters(self.story["id"])[0]
        self.assertEqual(stored.name, "Eldric the Elder")
        self.assertEqual(stored.notes, "Retired adventurer")

    def test_clearing_appearance_and_notes_to_empty_string(self) -> None:
        response = self.client.patch(self.url, json={"appearance": "", "notes": ""})
        self.assertEqual(response.status_code, 200, response.text)
        updated = response.json()["character"]
        self.assertEqual(updated["appearance"], "")
        self.assertEqual(updated["notes"], "")

    def test_set_reference_image_path(self) -> None:
        response = self.client.patch(
            self.url, json={"reference_image_path": "refs/new.png"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json()["character"]["reference_image_path"], "refs/new.png"
        )

    def test_explicit_null_clears_reference_image_path(self) -> None:
        response = self.client.patch(self.url, json={"reference_image_path": None})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(response.json()["character"]["reference_image_path"])
        self.assertIsNone(
            self.store.list_characters(self.story["id"])[0].reference_image_path
        )

    def test_null_with_other_field_clears_reference_and_updates_other(self) -> None:
        response = self.client.patch(
            self.url, json={"name": "Eldric II", "reference_image_path": None}
        )
        self.assertEqual(response.status_code, 200, response.text)
        updated = response.json()["character"]
        self.assertEqual(updated["name"], "Eldric II")
        self.assertIsNone(updated["reference_image_path"])

    def test_omitted_reference_image_path_is_kept(self) -> None:
        response = self.client.patch(self.url, json={"notes": "Still knows rumors"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json()["character"]["reference_image_path"], "refs/eldric.png"
        )

    def test_empty_body_leaves_character_unchanged(self) -> None:
        response = self.client.patch(self.url, json={})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["character"], self.character)

    def test_blank_name_returns_400_without_changes(self) -> None:
        for name in ("", "   "):
            with self.subTest(name=name):
                response = self.client.patch(self.url, json={"name": name})
                self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(self.list_characters(self.story["id"]), [self.character])

    def test_missing_story_returns_404(self) -> None:
        response = self.client.patch(
            f"/api/stories/999/characters/{self.character['id']}", json={"name": "X"}
        )
        self.assertEqual(response.status_code, 404, response.text)
        self.assertEqual(self.list_characters(self.story["id"]), [self.character])

    def test_missing_character_returns_404(self) -> None:
        response = self.client.patch(
            f"/api/stories/{self.story['id']}/characters/999", json={"name": "X"}
        )
        self.assertEqual(response.status_code, 404, response.text)

    def test_cross_story_character_returns_404_without_modifying_it(self) -> None:
        other = self.create_story("Other story")
        other_character = self.add(other["id"], "Belonging to other")
        response = self.client.patch(
            f"/api/stories/{self.story['id']}/characters/{other_character['id']}",
            json={"name": "Hijacked", "reference_image_path": None},
        )
        self.assertEqual(response.status_code, 404, response.text)
        self.assertEqual(self.list_characters(other["id"]), [other_character])
        self.assertEqual(self.list_characters(self.story["id"]), [self.character])


# ---------------------------------------------------------------------------
# DELETE /api/stories/{story_id}/characters/{character_id}
# ---------------------------------------------------------------------------


class DeleteCharacterRouteTests(CharacterTestCase):
    def test_deletes_character(self) -> None:
        story = self.create_story()
        keep = self.add(story["id"], "Keep")
        remove = self.add(story["id"], "Remove")
        response = self.client.delete(
            f"/api/stories/{story['id']}/characters/{remove['id']}"
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json(), {"deleted": True, "character_id": remove["id"]}
        )
        self.assertEqual(self.list_characters(story["id"]), [keep])
        self.assertEqual(
            [c.name for c in self.store.list_characters(story["id"])], ["Keep"]
        )

    def test_missing_story_returns_404(self) -> None:
        story = self.create_story()
        character = self.add(story["id"])
        response = self.client.delete(
            f"/api/stories/999/characters/{character['id']}"
        )
        self.assertEqual(response.status_code, 404, response.text)
        self.assertEqual(self.list_characters(story["id"]), [character])

    def test_missing_character_returns_404(self) -> None:
        story = self.create_story()
        response = self.client.delete(
            f"/api/stories/{story['id']}/characters/999"
        )
        self.assertEqual(response.status_code, 404, response.text)
        self.assertIn("999", response.json()["detail"])
        self.assertNotEqual(response.json()["detail"], "Not Found")

    def test_second_delete_returns_404(self) -> None:
        story = self.create_story()
        character = self.add(story["id"])
        url = f"/api/stories/{story['id']}/characters/{character['id']}"
        self.assertEqual(self.client.delete(url).status_code, 200)
        self.assertEqual(self.client.delete(url).status_code, 404)

    def test_cross_story_character_returns_404_without_deleting_it(self) -> None:
        story_a = self.create_story("A")
        story_b = self.create_story("B")
        b_character = self.add(story_b["id"], "B's character")
        response = self.client.delete(
            f"/api/stories/{story_a['id']}/characters/{b_character['id']}"
        )
        self.assertEqual(response.status_code, 404, response.text)
        self.assertEqual(self.list_characters(story_b["id"]), [b_character])


# ---------------------------------------------------------------------------
# Prompt integration
# ---------------------------------------------------------------------------


class PromptIntegrationTests(CharacterTestCase):
    def system_message(self, calls: list[dict[str, Any]]) -> str:
        self.assertEqual(len(calls), 1)
        messages = calls[0]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        return messages[0]["content"]

    def test_characters_added_via_api_appear_in_chat_system_message(self) -> None:
        story = self.create_story("Hollow", setup_prompt="You are a tavern keeper.")
        self.add(
            story["id"],
            "Eldric",
            appearance="Grizzled innkeeper",
            notes="Knows every rumor",
        )
        self.add(story["id"], "Mara", appearance="Red-haired scout")
        response = self.client.post(
            f"/api/stories/{story['id']}/messages", json={"content": "Who is here?"}
        )
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(
            self.system_message(self.fake.chat_calls),
            "You are a tavern keeper.\n\n"
            "Characters:\n"
            "- Eldric: Grizzled innkeeper (Knows every rumor)\n"
            "- Mara: Red-haired scout\n\n"
            "Visual style: photorealistic\n\n"
            "There is a player insert character in this story who represents the user. "
            "Never think, speak, feel, decide, or act on behalf of the user's character. "
            "Only narrate the world, the environment, and the other characters (NPCs), "
            "then stop to let the user decide their own character's thoughts, words, and actions.",
        )

    def test_updated_character_and_story_memory_appear_in_stream_system_message(
        self,
    ) -> None:
        story = self.create_story("Hollow", setup_prompt="Setup.")
        character = self.add(story["id"], "Eldric", appearance="Grizzled")
        patch = self.client.patch(
            f"/api/stories/{story['id']}/characters/{character['id']}",
            json={"appearance": "Scarred veteran", "notes": "Owes a debt"},
        )
        self.assertEqual(patch.status_code, 200, patch.text)
        memory = self.client.patch(
            f"/api/stories/{story['id']}",
            json={"story_memory": "It is midnight and the fire is low."},
        )
        self.assertEqual(memory.status_code, 200, memory.text)
        response = self.client.post(
            f"/api/stories/{story['id']}/messages/stream", json={"content": "Hello"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            self.system_message(self.fake.stream_calls),
            "Setup.\n\n"
            "Story memory:\nIt is midnight and the fire is low.\n\n"
            "Characters:\n"
            "- Eldric: Scarred veteran (Owes a debt)\n\n"
            "Visual style: photorealistic\n\n"
            "There is a player insert character in this story who represents the user. "
            "Never think, speak, feel, decide, or act on behalf of the user's character. "
            "Only narrate the world, the environment, and the other characters (NPCs), "
            "then stop to let the user decide their own character's thoughts, words, and actions.",
        )

    def test_deleted_character_is_removed_from_next_turn(self) -> None:
        story = self.create_story("Hollow", setup_prompt="Setup.")
        character = self.add(story["id"], "Ghost", appearance="Pale")
        self.add(story["id"], "Mara")
        response = self.client.delete(
            f"/api/stories/{story['id']}/characters/{character['id']}"
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.client.post(
            f"/api/stories/{story['id']}/messages", json={"content": "Hi"}
        )
        system = self.system_message(self.fake.chat_calls)
        self.assertNotIn("Ghost", system)
        self.assertIn("- Mara", system)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


class CharacterMemoryUiTests(CharacterTestCase):
    def html(self) -> str:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        return response.text

    def js(self) -> str:
        response = self.client.get("/static/app.js")
        self.assertEqual(response.status_code, 200)
        return response.text

    def test_index_has_memory_and_cast_hooks(self) -> None:
        html = self.html()
        for element_id in (
            "story-details-button",
            "story-details-panel",
            "story-memory-form",
            "edit-setup-prompt",
            "edit-story-memory",
            "edit-visual-style",
            "story-memory-status",
            "character-list",
            "character-form",
            "character-name-input",
            "character-description-input",
            "character-appearance-input",
        ):
            with self.subTest(element_id=element_id):
                self.assertIn(f'id="{element_id}"', html)

    def test_panel_is_inside_chat_view_and_hidden_by_default(self) -> None:
        html = self.html()
        chat_start = html.find('id="chat-view"')
        panel = html.find('id="story-details-panel"')
        self.assertNotEqual(chat_start, -1)
        self.assertGreater(panel, chat_start)
        self.assertGreater(html.find('id="composer-form"'), panel)
        tag = re.search(r'<[^>]*id="story-details-panel"[^>]*>', html)
        self.assertIsNotNone(tag)
        self.assertRegex(tag.group(0), r"\bhidden\b")

    def test_toggle_button_is_in_chat_heading(self) -> None:
        html = self.html()
        heading_start = html.find('class="chat-heading"')
        heading_end = html.find('id="story-details-panel"')
        button = html.find('id="story-details-button"')
        self.assertNotEqual(heading_start, -1)
        self.assertGreater(button, heading_start)
        self.assertLess(button, heading_end)
        self.assertIn("Memory &amp; Cast", html)

    def test_memory_form_fields_are_named(self) -> None:
        html = self.html()
        self.assertRegex(
            html,
            r'<textarea[^>]*id="edit-setup-prompt"[^>]*name="setup_prompt"'
            r'|<textarea[^>]*name="setup_prompt"[^>]*id="edit-setup-prompt"',
        )
        self.assertRegex(
            html,
            r'<textarea[^>]*id="edit-story-memory"[^>]*name="story_memory"'
            r'|<textarea[^>]*name="story_memory"[^>]*id="edit-story-memory"',
        )
        select = re.search(
            r'<select[^>]*id="edit-visual-style"[^>]*>(.*?)</select>', html, re.S
        )
        self.assertIsNotNone(select)
        for value in (
            "photorealistic",
            "anime",
            "digital-art",
            "oil-painting",
            "watercolor",
        ):
            with self.subTest(value=value):
                self.assertIn(f'value="{value}"', select.group(1))

    def test_js_calls_character_and_story_patch_apis(self) -> None:
        js = self.js()
        self.assertIn("/characters", js)
        self.assertIn("/api/stories/", js)
        self.assertIn("PATCH", js)
        self.assertIn("DELETE", js)
        self.assertIn("confirm(", js)
        self.assertIn("story-details-panel", js)
        self.assertNotIn("innerHTML", js)

    def test_css_styles_details_panel(self) -> None:
        css = self.client.get("/static/styles.css").text
        self.assertIn("story-details-panel", css)
        self.assertIn("character-list", css)

    def test_existing_page_hooks_still_present(self) -> None:
        html = self.html()
        for element_id in (
            "story-list",
            "new-story-form",
            "chat-view",
            "composer-form",
            "delete-story-button",
        ):
            with self.subTest(element_id=element_id):
                self.assertIn(f'id="{element_id}"', html)


if __name__ == "__main__":
    unittest.main()
