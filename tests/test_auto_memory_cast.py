"""Tests for one-tap auto-update of Story Memory and characters.

Spec: docs/specs/06-auto-memory-cast.md

Stdlib unittest only. Each test uses its own tempfile.TemporaryDirectory()
database and a fake Ollama client, so no network calls are made and the real
``data/`` folder is never touched.
"""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.ollama import OllamaConnectionError, OllamaError
from app.main import create_app
from app.storage import StoryStore

DEFAULT_MODEL = "default-model:latest"
STORY_MODEL = "story-model:latest"
REQUEST_MODEL = "request-model:latest"

NO_MESSAGES_DETAIL = "Cannot auto-update memory for a story with no messages."

HAPPY_REPLY = {
    "story_memory": "Eldric runs the inn. Mara arrived at dusk carrying a sealed letter.",
    "characters": [
        {
            "name": "Eldric",
            "notes": "Innkeeper who knows every rumor",
            "appearance": "Grizzled, grey beard",
        },
        {
            "name": "Mara",
            "notes": "Scout carrying a sealed letter",
            "appearance": "Short dark hair, green cloak",
        },
    ],
}


class FakeOllamaClient:
    """Stand-in for OllamaClient that records chat calls and returns a canned reply."""

    def __init__(self, reply: str = "The tavern door creaks open.") -> None:
        self.reply = reply
        self.error: Exception | None = None
        self.chat_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []

    def list_models(self) -> list[str]:
        return [DEFAULT_MODEL]

    def chat(self, model, messages, options=None, format=None) -> str:
        self.chat_calls.append(
            {
                "model": model,
                "messages": [dict(m) for m in messages],
                "options": options,
                "format": format,
            }
        )
        if self.error is not None:
            raise self.error
        return self.reply

    def chat_stream(self, model, messages, options=None):
        self.stream_calls.append(
            {"model": model, "messages": [dict(m) for m in messages], "options": options}
        )
        yield self.reply

    def prompt_text(self) -> str:
        """All message contents of the most recent chat call, joined."""
        assert self.chat_calls, "chat was not called"
        return "\n".join(str(m.get("content", "")) for m in self.chat_calls[-1]["messages"])


class AutoMemoryTestCase(unittest.TestCase):
    settings_model = DEFAULT_MODEL

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "nested" / "jiraiya_sense.db"
        self.store = StoryStore(self.db_path)
        self.fake = FakeOllamaClient(reply=json.dumps(HAPPY_REPLY))
        settings = Settings(ollama_model=self.settings_model, db_path=str(self.db_path))
        self.app = create_app(
            settings=settings, ollama_client=self.fake, story_store=self.store
        )
        self.client = TestClient(self.app)

    # -- helpers -----------------------------------------------------------

    def create_story(self, title: str = "Rainy Mountain Town", **fields: Any):
        return self.store.create_story(title, **fields)

    def story_with_messages(self, **fields: Any):
        story = self.create_story(
            setup_prompt="A stormy night in a mountain inn.", **fields
        )
        self.store.append_message(story.id, "user", "I push open the inn door.")
        self.store.append_message(
            story.id, "assistant", "Eldric looks up from the bar as Mara slips in."
        )
        return self.store.get_story(story.id)

    def auto(self, story_id: int, body: Any = ..., **kwargs: Any):
        url = f"/api/stories/{story_id}/auto-memory"
        if body is ...:
            return self.client.post(url, **kwargs)
        return self.client.post(url, json=body, **kwargs)

    def snapshot(self, story_id: int) -> tuple[dict, list[dict]]:
        story = asdict(self.store.get_story(story_id))
        characters = [asdict(c) for c in self.store.list_characters(story_id)]
        return story, characters


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class AutoMemoryValidationTests(AutoMemoryTestCase):
    def test_missing_story_returns_404(self) -> None:
        response = self.auto(999, {})
        self.assertEqual(response.status_code, 404, response.text)
        self.assertIn("Story 999 not found", response.json()["detail"])
        self.assertEqual(self.fake.chat_calls, [])

    def test_story_with_no_messages_returns_400(self) -> None:
        story = self.create_story()
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()["detail"], NO_MESSAGES_DETAIL)
        self.assertEqual(self.fake.chat_calls, [])

    def test_missing_story_takes_precedence_over_no_model(self) -> None:
        response = self.auto(4242)
        self.assertEqual(response.status_code, 404, response.text)
        self.assertIn("Story 4242 not found", response.json()["detail"])


class AutoMemoryNoModelTests(AutoMemoryTestCase):
    settings_model = ""

    def test_no_model_resolved_returns_400(self) -> None:
        story = self.story_with_messages()
        before = self.snapshot(story.id)
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("model", response.json()["detail"].lower())
        self.assertEqual(self.fake.chat_calls, [])
        self.assertEqual(self.snapshot(story.id), before)

    def test_blank_models_count_as_missing(self) -> None:
        story = self.story_with_messages(model="   ")
        response = self.auto(story.id, {"model": "  "})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(self.fake.chat_calls, [])

    def test_story_model_is_enough(self) -> None:
        story = self.story_with_messages(model=STORY_MODEL)
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["model"], STORY_MODEL)


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------


class AutoMemoryHappyPathTests(AutoMemoryTestCase):
    def test_raw_json_updates_memory_and_adds_characters(self) -> None:
        story = self.story_with_messages(story_memory="Old pinned note.")
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(set(data), {"story", "characters", "model"})
        self.assertEqual(data["model"], DEFAULT_MODEL)
        self.assertEqual(data["story"]["id"], story.id)
        self.assertEqual(data["story"]["story_memory"], HAPPY_REPLY["story_memory"])
        self.assertIn("visual_style", data["story"])
        self.assertEqual([c["name"] for c in data["characters"]], ["Eldric", "Mara"])
        self.assertEqual(data["characters"][1]["appearance"], "Short dark hair, green cloak")
        self.assertEqual(data["characters"][0]["notes"], "Innkeeper who knows every rumor")

        # Persisted in SQLite.
        self.assertEqual(
            self.store.get_story(story.id).story_memory, HAPPY_REPLY["story_memory"]
        )
        stored = self.store.list_characters(story.id)
        self.assertEqual([c.name for c in stored], ["Eldric", "Mara"])
        self.assertEqual(stored[1].notes, "Scout carrying a sealed letter")
        self.assertEqual(len(self.fake.chat_calls), 1)

    def test_markdown_fenced_json_reply(self) -> None:
        story = self.story_with_messages()
        self.fake.reply = "```json\n" + json.dumps(HAPPY_REPLY, indent=2) + "\n```"
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json()["story"]["story_memory"], HAPPY_REPLY["story_memory"]
        )
        self.assertEqual(len(self.store.list_characters(story.id)), 2)

    def test_markdown_fence_without_language_and_surrounding_text(self) -> None:
        story = self.story_with_messages()
        self.fake.reply = (
            "Sure, here is the summary:\n```\n" + json.dumps(HAPPY_REPLY) + "\n```\nDone."
        )
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(self.store.list_characters(story.id)), 2)

    def test_json_embedded_in_prose(self) -> None:
        story = self.story_with_messages()
        self.fake.reply = (
            "Here you go: " + json.dumps(HAPPY_REPLY) + " Hope that helps!"
        )
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            self.store.get_story(story.id).story_memory, HAPPY_REPLY["story_memory"]
        )
        self.assertEqual(len(self.store.list_characters(story.id)), 2)

    def test_does_not_append_messages(self) -> None:
        story = self.story_with_messages()
        before = [asdict(m) for m in self.store.list_messages(story.id)]
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        after = [asdict(m) for m in self.store.list_messages(story.id)]
        self.assertEqual(after, before)

    def test_updated_memory_and_characters_feed_next_chat_turn(self) -> None:
        story = self.story_with_messages()
        self.assertEqual(self.auto(story.id, {}).status_code, 200)
        self.fake.reply = "Eldric nods."
        response = self.client.post(
            f"/api/stories/{story.id}/messages", json={"content": "I sit down."}
        )
        self.assertEqual(response.status_code, 201, response.text)
        system = self.fake.chat_calls[-1]["messages"][0]["content"]
        self.assertIn(HAPPY_REPLY["story_memory"], system)
        self.assertIn("Mara", system)


# ---------------------------------------------------------------------------
# Upsert behaviour
# ---------------------------------------------------------------------------


class AutoMemoryUpsertTests(AutoMemoryTestCase):
    def test_case_insensitive_match_updates_and_preserves_reference_image(self) -> None:
        story = self.story_with_messages()
        eldric = self.store.add_character(
            story.id,
            "Eldric",
            appearance="Old look",
            notes="Old notes",
            reference_image_path="refs/eldric.png",
        )
        self.fake.reply = json.dumps(
            {
                "story_memory": "Updated memory.",
                "characters": [
                    {
                        "name": "  ELDRIC ",
                        "notes": "Innkeeper, secretly a retired knight",
                        "appearance": "Grey beard, scar on left cheek",
                    },
                    {"name": "Mara", "notes": "Scout", "appearance": "Green cloak"},
                ],
            }
        )
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)

        stored = self.store.list_characters(story.id)
        self.assertEqual(len(stored), 2)
        updated = stored[0]
        self.assertEqual(updated.id, eldric.id)
        self.assertEqual(updated.name, "Eldric")
        self.assertEqual(updated.notes, "Innkeeper, secretly a retired knight")
        self.assertEqual(updated.appearance, "Grey beard, scar on left cheek")
        self.assertEqual(updated.reference_image_path, "refs/eldric.png")
        self.assertEqual(stored[1].name, "Mara")
        self.assertEqual(
            [c["id"] for c in response.json()["characters"]], [c.id for c in stored]
        )

    def test_match_is_scoped_to_story(self) -> None:
        other = self.create_story("Other")
        other_eldric = self.store.add_character(other.id, "Eldric", notes="Other story")
        story = self.story_with_messages()
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            [c.name for c in self.store.list_characters(story.id)], ["Eldric", "Mara"]
        )
        untouched = self.store.list_characters(other.id)
        self.assertEqual(len(untouched), 1)
        self.assertEqual(untouched[0].id, other_eldric.id)
        self.assertEqual(untouched[0].notes, "Other story")

    def test_blank_name_and_non_dict_entries_are_skipped(self) -> None:
        story = self.story_with_messages()
        self.fake.reply = json.dumps(
            {
                "story_memory": "Memory.",
                "characters": [
                    {"name": "   ", "notes": "nobody"},
                    {"notes": "no name"},
                    {"name": 42},
                    "just a string",
                    None,
                    {"name": "Mara", "notes": "Scout"},
                ],
            }
        )
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        stored = self.store.list_characters(story.id)
        self.assertEqual([c.name for c in stored], ["Mara"])
        self.assertEqual(stored[0].notes, "Scout")
        self.assertEqual(stored[0].appearance, "")

    def test_repeated_new_name_in_reply_does_not_duplicate(self) -> None:
        story = self.story_with_messages()
        self.fake.reply = json.dumps(
            {
                "characters": [
                    {"name": "Mara", "notes": "Scout"},
                    {"name": "mara", "appearance": "Green cloak"},
                ]
            }
        )
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        stored = self.store.list_characters(story.id)
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0].appearance, "Green cloak")

    def test_missing_or_non_string_fields_keep_existing_values(self) -> None:
        story = self.story_with_messages()
        self.store.add_character(
            story.id, "Eldric", appearance="Grey beard", notes="Innkeeper"
        )
        self.fake.reply = json.dumps(
            {"characters": [{"name": "Eldric", "notes": None, "appearance": 7}]}
        )
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        stored = self.store.list_characters(story.id)
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0].notes, "Innkeeper")
        self.assertEqual(stored[0].appearance, "Grey beard")

    def test_blank_or_missing_story_memory_keeps_existing(self) -> None:
        for reply in (
            {"story_memory": "   ", "characters": []},
            {"characters": []},
            {"story_memory": None},
            {"story_memory": 12},
        ):
            with self.subTest(reply=reply):
                story = self.story_with_messages(story_memory="Keep me.")
                self.fake.reply = json.dumps(reply)
                response = self.auto(story.id, {})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(self.store.get_story(story.id).story_memory, "Keep me.")
                self.assertEqual(response.json()["story"]["story_memory"], "Keep me.")

    def test_characters_not_a_list_is_ignored(self) -> None:
        story = self.story_with_messages()
        self.store.add_character(story.id, "Eldric", notes="Innkeeper")
        self.fake.reply = json.dumps(
            {"story_memory": "New memory.", "characters": "Eldric, Mara"}
        )
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.store.get_story(story.id).story_memory, "New memory.")
        self.assertEqual(
            [c.name for c in self.store.list_characters(story.id)], ["Eldric"]
        )

    def test_unmentioned_characters_are_kept(self) -> None:
        story = self.story_with_messages()
        self.store.add_character(story.id, "Bram", notes="Blacksmith")
        self.fake.reply = json.dumps(
            {"story_memory": "Memory.", "characters": [{"name": "Mara"}]}
        )
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            [c.name for c in self.store.list_characters(story.id)], ["Bram", "Mara"]
        )


# ---------------------------------------------------------------------------
# Model precedence, body handling, options
# ---------------------------------------------------------------------------


class AutoMemoryModelTests(AutoMemoryTestCase):
    def used_model(self) -> str:
        self.assertEqual(len(self.fake.chat_calls), 1)
        return self.fake.chat_calls[0]["model"]

    def test_request_model_wins_over_story_and_settings(self) -> None:
        story = self.story_with_messages(model=STORY_MODEL)
        response = self.auto(story.id, {"model": REQUEST_MODEL})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.used_model(), REQUEST_MODEL)
        self.assertEqual(response.json()["model"], REQUEST_MODEL)

    def test_story_model_wins_over_settings(self) -> None:
        story = self.story_with_messages(model=STORY_MODEL)
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.used_model(), STORY_MODEL)
        self.assertEqual(response.json()["model"], STORY_MODEL)

    def test_settings_model_is_fallback(self) -> None:
        story = self.story_with_messages()
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.used_model(), DEFAULT_MODEL)

    def test_blank_request_model_falls_back_to_story_model(self) -> None:
        story = self.story_with_messages(model=STORY_MODEL)
        response = self.auto(story.id, {"model": "   "})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.used_model(), STORY_MODEL)

    def test_omitted_body_is_valid(self) -> None:
        story = self.story_with_messages(model=STORY_MODEL)
        response = self.auto(story.id)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.used_model(), STORY_MODEL)
        self.assertEqual(
            self.store.get_story(story.id).story_memory, HAPPY_REPLY["story_memory"]
        )

    def test_empty_json_object_body_is_valid(self) -> None:
        story = self.story_with_messages()
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["model"], DEFAULT_MODEL)

    def test_options_are_passed_to_chat(self) -> None:
        story = self.story_with_messages()
        response = self.auto(story.id, {"options": {"temperature": 0.2}})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.fake.chat_calls[0]["options"], {"temperature": 0.2})

    def test_auto_memory_requests_json_format_from_model(self) -> None:
        story = self.story_with_messages()
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(self.fake.chat_calls), 1)
        self.assertEqual(self.fake.chat_calls[0]["format"], "json")

    def test_auto_memory_requests_json_format_with_options(self) -> None:
        story = self.story_with_messages()
        response = self.auto(story.id, {"options": {"temperature": 0.2}})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.fake.chat_calls[0]["format"], "json")
        self.assertEqual(self.fake.chat_calls[0]["options"], {"temperature": 0.2})


# ---------------------------------------------------------------------------
# Prompt contents
# ---------------------------------------------------------------------------


class AutoMemoryPromptTests(AutoMemoryTestCase):
    def test_prompt_includes_setup_memory_characters_and_messages(self) -> None:
        story = self.story_with_messages(story_memory="The letter is from the queen.")
        self.store.add_character(
            story.id, "Eldric", appearance="Grey beard", notes="Innkeeper"
        )
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)

        call = self.fake.chat_calls[0]
        self.assertTrue(call["messages"])
        for message in call["messages"]:
            self.assertIn(message["role"], ("system", "user", "assistant"))
            self.assertIsInstance(message["content"], str)

        prompt = self.fake.prompt_text()
        for needle in (
            "A stormy night in a mountain inn.",
            "The letter is from the queen.",
            "Eldric",
            "Grey beard",
            "Innkeeper",
            "I push open the inn door.",
            "Eldric looks up from the bar as Mara slips in.",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, prompt)
        self.assertIn("story_memory", prompt)
        self.assertIn("characters", prompt)
        self.assertRegex(prompt.lower(), r"only[^.]*json|json[^.]*only")


    def test_prompt_describes_json_keys_and_character_fields(self) -> None:
        story = self.story_with_messages()
        response = self.auto(story.id, {})
        self.assertEqual(response.status_code, 200, response.text)
        prompt = self.fake.prompt_text()
        for key in ('"story_memory"', '"characters"', '"name"', '"notes"', '"appearance"'):
            with self.subTest(key=key):
                self.assertIn(key, prompt)
        self.assertIn("single JSON object", prompt)

    def test_prompt_uses_state_before_update(self) -> None:
        story = self.story_with_messages(story_memory="Before update marker.")
        self.assertEqual(self.auto(story.id, {}).status_code, 200)
        self.assertIn("Before update marker.", self.fake.prompt_text())


# ---------------------------------------------------------------------------
# Errors leave the database untouched
# ---------------------------------------------------------------------------


class AutoMemoryErrorTests(AutoMemoryTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.story = self.story_with_messages(story_memory="Original memory.")
        self.store.add_character(
            self.story.id,
            "Eldric",
            appearance="Grey beard",
            notes="Innkeeper",
            reference_image_path="refs/eldric.png",
        )
        self.before = self.snapshot(self.story.id)

    def assert_untouched(self) -> None:
        self.assertEqual(self.snapshot(self.story.id), self.before)

    def test_invalid_json_returns_502(self) -> None:
        self.fake.reply = "I cannot summarize this story, sorry {not json"
        response = self.auto(self.story.id, {})
        self.assertEqual(response.status_code, 502, response.text)
        self.assert_untouched()

    def test_plain_prose_returns_502(self) -> None:
        self.fake.reply = "Eldric is the innkeeper and Mara is a scout."
        response = self.auto(self.story.id, {})
        self.assertEqual(response.status_code, 502, response.text)
        self.assert_untouched()

    def test_json_array_returns_502(self) -> None:
        self.fake.reply = json.dumps([HAPPY_REPLY])
        response = self.auto(self.story.id, {})
        self.assertEqual(response.status_code, 502, response.text)
        self.assert_untouched()

    def test_empty_reply_returns_502(self) -> None:
        for reply in ("", "   \n  "):
            with self.subTest(reply=reply):
                self.fake.reply = reply
                response = self.auto(self.story.id, {})
                self.assertEqual(response.status_code, 502, response.text)
                self.assert_untouched()

    def test_ollama_error_returns_502(self) -> None:
        self.fake.error = OllamaError("Ollama returned HTTP 500: model crashed")
        response = self.auto(self.story.id, {})
        self.assertEqual(response.status_code, 502, response.text)
        self.assertIn("model crashed", response.json()["detail"])
        self.assert_untouched()

    def test_ollama_connection_error_returns_503(self) -> None:
        self.fake.error = OllamaConnectionError("Could not connect to Ollama")
        response = self.auto(self.story.id, {})
        self.assertEqual(response.status_code, 503, response.text)
        self.assertIn("Could not connect to Ollama", response.json()["detail"])
        self.assert_untouched()


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


class AutoMemoryUiTests(AutoMemoryTestCase):
    def html(self) -> str:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        return response.text

    def test_index_has_auto_memory_button_inside_details_panel(self) -> None:
        html = self.html()
        tag = re.search(r"<button[^>]*id=\"auto-memory-button\"[^>]*>", html)
        self.assertIsNotNone(tag, "missing #auto-memory-button")
        self.assertRegex(tag.group(0), r'type="button"')
        self.assertRegex(
            html,
            r'id="auto-memory-button"[^>]*>\s*Auto-update from story\s*</button>',
        )
        panel_start = html.find('id="story-details-panel"')
        panel_end = html.find('id="error-banner"')
        button = html.find('id="auto-memory-button"')
        self.assertNotEqual(panel_start, -1)
        self.assertGreater(button, panel_start)
        self.assertLess(button, panel_end)

    def test_js_calls_auto_memory_and_updates_status(self) -> None:
        js = self.client.get("/static/app.js").text
        self.assertIn("auto-memory-button", js)
        self.assertIn("/auto-memory", js)
        self.assertIn("Updated from story", js)
        self.assertIn("story-memory-status", js)
        self.assertIn("Updating", js)
        self.assertNotIn("innerHTML", js)

    def test_existing_memory_panel_hooks_still_present(self) -> None:
        html = self.html()
        for element_id in (
            "story-details-panel",
            "story-memory-form",
            "edit-story-memory",
            "story-memory-status",
            "character-list",
            "character-form",
        ):
            with self.subTest(element_id=element_id):
                self.assertIn(f'id="{element_id}"', html)


if __name__ == "__main__":
    unittest.main()
