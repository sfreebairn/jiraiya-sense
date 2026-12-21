"""Tests for the mobile-first LAN chat UI and story/chat/rollback API.

Spec: docs/specs/03-mobile-lan-chat-ui.md

Stdlib unittest only. Each test uses its own tempfile.TemporaryDirectory()
database and a fake Ollama client, so no network calls are made and the real
``data/`` folder is never touched.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest import mock

from fastapi.testclient import TestClient

from app.config import Settings, load_settings
from app.llm.ollama import OllamaConnectionError, OllamaError
from app.main import create_app
from app.storage import StoryStore

DEFAULT_MODEL = "default-model:latest"
STORY_MODEL = "story-model:latest"
REQUEST_MODEL = "request-model:latest"

STATIC_DIR = Path(__file__).resolve().parent.parent / "app" / "static"


class FakeOllamaClient:
    """Stand-in for OllamaClient that records chat calls."""

    def __init__(
        self,
        *,
        models: list[str] | None = None,
        reply: str = "Welcome to the Rusty Dagger.",
        error: Exception | None = None,
    ) -> None:
        self.models = models if models is not None else [DEFAULT_MODEL, STORY_MODEL]
        self.reply = reply
        self.error = error
        self.chat_calls: list[dict[str, Any]] = []

    def list_models(self) -> list[str]:
        if self.error is not None:
            raise self.error
        return list(self.models)

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: dict | None = None,
    ) -> str:
        self.chat_calls.append(
            {
                "model": model,
                "messages": [dict(message) for message in messages],
                "options": options,
            }
        )
        if self.error is not None:
            raise self.error
        return self.reply


class ChatUiTestCase(unittest.TestCase):
    default_model = DEFAULT_MODEL

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "nested" / "jiraiya_sense.db"
        self.store = StoryStore(self.db_path)
        self.fake = FakeOllamaClient()
        self.settings = Settings(
            ollama_model=self.default_model, db_path=str(self.db_path)
        )
        self.app = create_app(
            settings=self.settings,
            ollama_client=self.fake,
            story_store=self.store,
        )
        self.client = TestClient(self.app)

    def create_story(self, title: str = "Rainy Mountain Town", **fields: Any) -> dict:
        body = {"title": title, **fields}
        response = self.client.post("/api/stories", json=body)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["story"]

    def send(self, story_id: int, content: str = "Hello there", **fields: Any):
        return self.client.post(
            f"/api/stories/{story_id}/messages", json={"content": content, **fields}
        )

    def messages_in_db(self, story_id: int) -> list[tuple]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            return conn.execute(
                "SELECT role, content FROM messages WHERE story_id = ? ORDER BY id",
                (story_id,),
            ).fetchall()

    def set_updated_at(self, story_id: int, day: str) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute(
                    "UPDATE stories SET updated_at = ? WHERE id = ?",
                    (day + "T00:00:00.000000+00:00", story_id),
                )


# ---------------------------------------------------------------------------
# Settings and wiring
# ---------------------------------------------------------------------------


class SettingsDbPathTests(unittest.TestCase):
    def _env(self, **overrides: str) -> dict[str, str]:
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("JIRAIYA_DB_PATH", "DATA_DIR")
        }
        env.update(overrides)
        return env

    def test_default_db_path(self) -> None:
        self.assertEqual(Settings().db_path, "data/jiraiya_sense.db")
        with mock.patch.dict(os.environ, self._env(), clear=True):
            self.assertEqual(load_settings().db_path, "data/jiraiya_sense.db")

    def test_db_path_from_env(self) -> None:
        with mock.patch.dict(
            os.environ, self._env(JIRAIYA_DB_PATH="custom/stories.db"), clear=True
        ):
            self.assertEqual(load_settings().db_path, "custom/stories.db")

    def test_blank_db_path_env_falls_back_to_default(self) -> None:
        with mock.patch.dict(
            os.environ, self._env(JIRAIYA_DB_PATH="   "), clear=True
        ):
            self.assertEqual(load_settings().db_path, "data/jiraiya_sense.db")


class AppWiringTests(unittest.TestCase):
    def test_create_app_uses_given_story_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = StoryStore(Path(tmp) / "given.db")
            app = create_app(
                settings=Settings(), ollama_client=FakeOllamaClient(), story_store=store
            )
            self.assertIs(app.state.story_store, store)

    def test_create_app_builds_default_story_store_from_settings_db_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "from-settings" / "jiraiya_sense.db"
            app = create_app(
                settings=Settings(db_path=str(db_path)),
                ollama_client=FakeOllamaClient(),
            )
            self.assertIsInstance(app.state.story_store, StoryStore)
            self.assertEqual(Path(app.state.story_store.db_path), db_path)
            self.assertTrue(db_path.is_file())

    def test_stories_are_shared_between_store_and_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = StoryStore(Path(tmp) / "shared.db")
            story = store.create_story("Made in store")
            client = TestClient(
                create_app(
                    settings=Settings(),
                    ollama_client=FakeOllamaClient(),
                    story_store=store,
                )
            )
            response = client.get("/api/stories")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                [s["id"] for s in response.json()["stories"]], [story.id]
            )

    def test_existing_routes_still_work(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(
                create_app(
                    settings=Settings(),
                    ollama_client=FakeOllamaClient(),
                    story_store=StoryStore(Path(tmp) / "x.db"),
                )
            )
            self.assertEqual(client.get("/api/health").status_code, 200)
            self.assertEqual(client.get("/api/models").status_code, 200)
            response = client.post(
                "/api/chat",
                json={"model": "m", "messages": [{"role": "user", "content": "Hi"}]},
            )
            self.assertEqual(response.status_code, 200)


# ---------------------------------------------------------------------------
# Story routes
# ---------------------------------------------------------------------------


class ListStoriesTests(ChatUiTestCase):
    def test_empty_list(self) -> None:
        response = self.client.get("/api/stories")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"stories": []})

    def test_newest_updated_first(self) -> None:
        a = self.create_story("A")
        b = self.create_story("B")
        c = self.create_story("C")
        self.set_updated_at(a["id"], "2026-01-01")
        self.set_updated_at(b["id"], "2026-01-02")
        self.set_updated_at(c["id"], "2026-01-03")

        stories = self.client.get("/api/stories").json()["stories"]
        self.assertEqual([s["title"] for s in stories], ["C", "B", "A"])

        self.client.patch(f"/api/stories/{a['id']}", json={"story_memory": "Later"})
        stories = self.client.get("/api/stories").json()["stories"]
        self.assertEqual([s["title"] for s in stories], ["A", "C", "B"])

    def test_deleted_stories_are_not_listed(self) -> None:
        a = self.create_story("A")
        self.create_story("B")
        self.client.delete(f"/api/stories/{a['id']}")
        stories = self.client.get("/api/stories").json()["stories"]
        self.assertEqual([s["title"] for s in stories], ["B"])


class CreateStoryTests(ChatUiTestCase):
    def test_create_with_defaults(self) -> None:
        response = self.client.post("/api/stories", json={"title": "Tavern"})
        self.assertEqual(response.status_code, 201, response.text)
        data = response.json()
        self.assertEqual(set(data), {"story"})
        story = data["story"]
        self.assertEqual(
            set(story),
            {
                "id",
                "title",
                "setup_prompt",
                "story_memory",
                "visual_style",
                "model",
                "created_at",
                "updated_at",
            },
        )
        self.assertIsInstance(story["id"], int)
        self.assertEqual(story["title"], "Tavern")
        self.assertEqual(story["setup_prompt"], "")
        self.assertEqual(story["story_memory"], "")
        self.assertEqual(story["visual_style"], "photorealistic")
        self.assertEqual(story["model"], "")
        self.assertTrue(story["created_at"])
        self.assertEqual(story["created_at"], story["updated_at"])

    def test_create_with_all_fields(self) -> None:
        response = self.client.post(
            "/api/stories",
            json={
                "title": "Raven's Hollow",
                "setup_prompt": "You are Eldric, a tavern keeper.",
                "story_memory": "It is raining.",
                "visual_style": "oil-painting",
                "model": STORY_MODEL,
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        story = response.json()["story"]
        self.assertEqual(story["title"], "Raven's Hollow")
        self.assertEqual(story["setup_prompt"], "You are Eldric, a tavern keeper.")
        self.assertEqual(story["story_memory"], "It is raining.")
        self.assertEqual(story["visual_style"], "oil-painting")
        self.assertEqual(story["model"], STORY_MODEL)

        stored = self.store.get_story(story["id"])
        self.assertEqual(stored.style, "oil-painting")
        self.assertEqual(stored.model, STORY_MODEL)

    def test_create_rejects_blank_title(self) -> None:
        for title in ("", "   ", "\t\n"):
            with self.subTest(title=title):
                response = self.client.post("/api/stories", json={"title": title})
                self.assertEqual(response.status_code, 400, response.text)
                self.assertIn("detail", response.json())
        self.assertEqual(self.store.list_stories(), [])

    def test_create_without_title_is_rejected(self) -> None:
        response = self.client.post("/api/stories", json={"setup_prompt": "x"})
        self.assertIn(response.status_code, (400, 422))
        self.assertEqual(self.store.list_stories(), [])


class GetStoryTests(ChatUiTestCase):
    def test_returns_story_characters_and_messages(self) -> None:
        story = self.create_story("Hollow", setup_prompt="Setup")
        self.store.add_character(story["id"], "Eldric", appearance="Grizzled")
        self.store.add_character(story["id"], "Mara", notes="Scout")
        self.store.append_message(story["id"], "user", "Hello")
        self.store.append_message(story["id"], "assistant", "Welcome")

        response = self.client.get(f"/api/stories/{story['id']}")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(set(data), {"story", "characters", "messages"})
        self.assertEqual(data["story"]["id"], story["id"])
        self.assertEqual(data["story"]["setup_prompt"], "Setup")
        self.assertEqual([c["name"] for c in data["characters"]], ["Eldric", "Mara"])
        self.assertEqual(data["characters"][0]["appearance"], "Grizzled")
        self.assertEqual(
            set(data["characters"][0]),
            {
                "id",
                "story_id",
                "name",
                "appearance",
                "notes",
                "reference_image_path",
                "created_at",
            },
        )
        self.assertEqual(
            [(m["role"], m["content"]) for m in data["messages"]],
            [("user", "Hello"), ("assistant", "Welcome")],
        )
        self.assertEqual(
            set(data["messages"][0]),
            {"id", "story_id", "role", "content", "image_path", "created_at"},
        )

    def test_new_story_has_empty_characters_and_messages(self) -> None:
        story = self.create_story()
        data = self.client.get(f"/api/stories/{story['id']}").json()
        self.assertEqual(data["characters"], [])
        self.assertEqual(data["messages"], [])

    def test_only_returns_that_storys_data(self) -> None:
        a = self.create_story("A")
        b = self.create_story("B")
        self.store.add_character(b["id"], "Other")
        self.store.append_message(b["id"], "user", "Not A")
        data = self.client.get(f"/api/stories/{a['id']}").json()
        self.assertEqual(data["characters"], [])
        self.assertEqual(data["messages"], [])

    def test_missing_story_returns_404(self) -> None:
        response = self.client.get("/api/stories/9999")
        self.assertEqual(response.status_code, 404)
        self.assertIn("detail", response.json())


class UpdateStoryTests(ChatUiTestCase):
    def test_updates_only_given_fields(self) -> None:
        story = self.create_story(
            "Old", setup_prompt="setup", story_memory="memory", visual_style="anime"
        )
        response = self.client.patch(
            f"/api/stories/{story['id']}", json={"title": "New"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        updated = response.json()["story"]
        self.assertEqual(updated["title"], "New")
        self.assertEqual(updated["setup_prompt"], "setup")
        self.assertEqual(updated["story_memory"], "memory")
        self.assertEqual(updated["visual_style"], "anime")

    def test_updates_style_model_setup_and_memory(self) -> None:
        story = self.create_story("S")
        response = self.client.patch(
            f"/api/stories/{story['id']}",
            json={
                "setup_prompt": "New setup",
                "story_memory": "New memory",
                "visual_style": "watercolor",
                "model": STORY_MODEL,
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        updated = response.json()["story"]
        self.assertEqual(updated["title"], "S")
        self.assertEqual(updated["setup_prompt"], "New setup")
        self.assertEqual(updated["story_memory"], "New memory")
        self.assertEqual(updated["visual_style"], "watercolor")
        self.assertEqual(updated["model"], STORY_MODEL)
        self.assertEqual(self.store.get_story(story["id"]).style, "watercolor")

    def test_rejects_blank_title(self) -> None:
        story = self.create_story("Keep")
        response = self.client.patch(
            f"/api/stories/{story['id']}", json={"title": "   "}
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.store.get_story(story["id"]).title, "Keep")

    def test_missing_story_returns_404(self) -> None:
        response = self.client.patch("/api/stories/9999", json={"title": "X"})
        self.assertEqual(response.status_code, 404)

    def test_missing_story_with_blank_title_returns_404(self) -> None:
        response = self.client.patch("/api/stories/9999", json={"title": " "})
        self.assertEqual(response.status_code, 404)


class DeleteStoryTests(ChatUiTestCase):
    def test_delete_story(self) -> None:
        story = self.create_story("Gone")
        self.store.append_message(story["id"], "user", "Bye")
        response = self.client.delete(f"/api/stories/{story['id']}")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json(), {"deleted": True, "story_id": story["id"]}
        )
        self.assertEqual(
            self.client.get(f"/api/stories/{story['id']}").status_code, 404
        )
        self.assertEqual(self.messages_in_db(story["id"]), [])

    def test_missing_story_returns_404(self) -> None:
        response = self.client.delete("/api/stories/9999")
        self.assertEqual(response.status_code, 404)


# ---------------------------------------------------------------------------
# Chat route
# ---------------------------------------------------------------------------


class SendMessageTests(ChatUiTestCase):
    def test_returns_201_with_story_model_and_both_messages(self) -> None:
        story = self.create_story("Tavern")
        self.fake.reply = "Well met, traveler."
        response = self.send(story["id"], "Hello, keeper")
        self.assertEqual(response.status_code, 201, response.text)
        data = response.json()
        self.assertEqual(
            set(data), {"story", "model", "user_message", "assistant_message"}
        )
        self.assertEqual(data["story"]["id"], story["id"])
        self.assertEqual(data["model"], DEFAULT_MODEL)
        self.assertEqual(data["user_message"]["role"], "user")
        self.assertEqual(data["user_message"]["content"], "Hello, keeper")
        self.assertEqual(data["assistant_message"]["role"], "assistant")
        self.assertEqual(data["assistant_message"]["content"], "Well met, traveler.")
        self.assertLess(
            data["user_message"]["id"], data["assistant_message"]["id"]
        )

    def test_persists_both_messages(self) -> None:
        story = self.create_story("Tavern")
        self.fake.reply = "Well met."
        self.assertEqual(self.send(story["id"], "Hello").status_code, 201)
        self.assertEqual(
            self.messages_in_db(story["id"]),
            [("user", "Hello"), ("assistant", "Well met.")],
        )
        data = self.client.get(f"/api/stories/{story['id']}").json()
        self.assertEqual(len(data["messages"]), 2)

    def test_sending_bumps_story_updated_at_in_response(self) -> None:
        story = self.create_story("Tavern")
        self.set_updated_at(story["id"], "2000-01-01")
        data = self.send(story["id"], "Hello").json()
        self.assertGreater(data["story"]["updated_at"], "2000-01-02")

    def test_first_turn_without_context_sends_only_user_message(self) -> None:
        story = self.store.create_story("Plain", style="")
        response = self.send(story.id, "Hi")
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(len(self.fake.chat_calls), 1)
        self.assertEqual(
            self.fake.chat_calls[0]["messages"],
            [
                {
                    "role": "system",
                    "content": "There is a player insert character in this story who represents the user. "
                    "Never think, speak, feel, decide, or act on behalf of the user's character. "
                    "Only narrate the world, the environment, and the other characters (NPCs), "
                    "then stop to let the user decide their own character's thoughts, words, and actions.",
                },
                {"role": "user", "content": "Hi"},
            ],
        )

    def test_default_visual_style_is_included_as_system_message(self) -> None:
        story = self.create_story("Plain")
        self.send(story["id"], "Hi")
        self.assertEqual(
            self.fake.chat_calls[0]["messages"],
            [
                {
                    "role": "system",
                    "content": "Visual style: photorealistic\n\n"
                    "There is a player insert character in this story who represents the user. "
                    "Never think, speak, feel, decide, or act on behalf of the user's character. "
                    "Only narrate the world, the environment, and the other characters (NPCs), "
                    "then stop to let the user decide their own character's thoughts, words, and actions.",
                },
                {"role": "user", "content": "Hi"},
            ],
        )

    def test_system_message_combines_setup_memory_characters_and_style(self) -> None:
        story = self.create_story(
            "Hollow",
            setup_prompt="  You are Eldric, a tavern keeper.  ",
            story_memory=" It is raining. ",
            visual_style="oil-painting",
        )
        self.store.add_character(
            story["id"],
            "Eldric",
            appearance="Grizzled innkeeper",
            notes="Knows every rumor",
        )
        self.store.add_character(story["id"], "Mara", appearance="Red-haired scout")
        self.store.add_character(story["id"], "Ghost")

        self.send(story["id"], "Who are you?")

        messages = self.fake.chat_calls[0]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(
            messages[0]["content"],
            "You are Eldric, a tavern keeper.\n\n"
            "Story memory:\nIt is raining.\n\n"
            "Characters:\n"
            "- Eldric: Grizzled innkeeper (Knows every rumor)\n"
            "- Mara: Red-haired scout\n"
            "- Ghost\n\n"
            "Visual style: oil-painting\n\n"
            "There is a player insert character in this story who represents the user. "
            "Never think, speak, feel, decide, or act on behalf of the user's character. "
            "Only narrate the world, the environment, and the other characters (NPCs), "
            "then stop to let the user decide their own character's thoughts, words, and actions.",
        )
        self.assertEqual(messages[-1], {"role": "user", "content": "Who are you?"})

    def test_system_message_with_only_story_memory(self) -> None:
        story = self.store.create_story("M", story_memory="The bridge is out.", style="")
        self.send(story.id, "Where now?")
        self.assertEqual(
            self.fake.chat_calls[0]["messages"][0],
            {
                "role": "system",
                "content": "Story memory:\nThe bridge is out.\n\n"
                "There is a player insert character in this story who represents the user. "
                "Never think, speak, feel, decide, or act on behalf of the user's character. "
                "Only narrate the world, the environment, and the other characters (NPCs), "
                "then stop to let the user decide their own character's thoughts, words, and actions.",
            },
        )

    def test_history_includes_prior_messages_in_order(self) -> None:
        story = self.create_story("Hollow", setup_prompt="Setup text")
        self.store.append_message(story["id"], "user", "First")
        self.store.append_message(story["id"], "assistant", "Second")
        self.store.append_message(story["id"], "user", "Third")
        self.store.append_message(story["id"], "assistant", "Fourth")

        self.send(story["id"], "Fifth")

        self.assertEqual(
            self.fake.chat_calls[0]["messages"],
            [
                {
                    "role": "system",
                    "content": "Setup text\n\nVisual style: photorealistic\n\n"
                    "There is a player insert character in this story who represents the user. "
                    "Never think, speak, feel, decide, or act on behalf of the user's character. "
                    "Only narrate the world, the environment, and the other characters (NPCs), "
                    "then stop to let the user decide their own character's thoughts, words, and actions.",
                },
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Second"},
                {"role": "user", "content": "Third"},
                {"role": "assistant", "content": "Fourth"},
                {"role": "user", "content": "Fifth"},
            ],
        )

    def test_history_after_rollback_excludes_removed_messages(self) -> None:
        story = self.create_story("Hollow")
        first = self.store.append_message(story["id"], "user", "First")
        self.store.append_message(story["id"], "assistant", "Second")
        self.store.rollback_to_message(story["id"], first.id)

        self.send(story["id"], "Again")

        contents = [m["content"] for m in self.fake.chat_calls[0]["messages"]]
        self.assertEqual(contents[-2:], ["First", "Again"])
        self.assertNotIn("Second", contents)

    def test_forwards_options(self) -> None:
        story = self.create_story("Hollow")
        self.send(story["id"], "Hi", options={"temperature": 0.7})
        self.assertEqual(self.fake.chat_calls[0]["options"], {"temperature": 0.7})

    def test_options_default_to_none(self) -> None:
        story = self.create_story("Hollow")
        self.send(story["id"], "Hi")
        self.assertIsNone(self.fake.chat_calls[0]["options"])

    def test_rejects_blank_content(self) -> None:
        story = self.create_story("Hollow")
        for content in ("", "   ", "\n"):
            with self.subTest(content=content):
                response = self.send(story["id"], content)
                self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(self.fake.chat_calls, [])
        self.assertEqual(self.messages_in_db(story["id"]), [])

    def test_missing_story_returns_404(self) -> None:
        response = self.send(9999, "Hello")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.fake.chat_calls, [])


class ModelPrecedenceTests(ChatUiTestCase):
    def test_request_model_wins(self) -> None:
        story = self.create_story("S", model=STORY_MODEL)
        response = self.send(story["id"], "Hi", model=REQUEST_MODEL)
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(self.fake.chat_calls[0]["model"], REQUEST_MODEL)
        self.assertEqual(response.json()["model"], REQUEST_MODEL)

    def test_story_model_used_when_request_has_none(self) -> None:
        story = self.create_story("S", model=STORY_MODEL)
        response = self.send(story["id"], "Hi")
        self.assertEqual(response.json()["model"], STORY_MODEL)
        self.assertEqual(self.fake.chat_calls[0]["model"], STORY_MODEL)

    def test_blank_request_model_falls_back_to_story_model(self) -> None:
        story = self.create_story("S", model=STORY_MODEL)
        response = self.send(story["id"], "Hi", model="   ")
        self.assertEqual(response.json()["model"], STORY_MODEL)

    def test_settings_model_used_when_story_has_none(self) -> None:
        story = self.create_story("S")
        response = self.send(story["id"], "Hi")
        self.assertEqual(response.json()["model"], DEFAULT_MODEL)
        self.assertEqual(self.fake.chat_calls[0]["model"], DEFAULT_MODEL)


class NoModelTests(ChatUiTestCase):
    default_model = ""

    def test_returns_400_when_no_model_available(self) -> None:
        story = self.create_story("S")
        response = self.send(story["id"], "Hi")
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("detail", response.json())
        self.assertEqual(self.fake.chat_calls, [])
        self.assertEqual(self.messages_in_db(story["id"]), [])

    def test_request_model_still_works_without_defaults(self) -> None:
        story = self.create_story("S")
        response = self.send(story["id"], "Hi", model=REQUEST_MODEL)
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["model"], REQUEST_MODEL)


class OllamaFailureTests(ChatUiTestCase):
    def test_connection_error_returns_503_and_saves_nothing(self) -> None:
        story = self.create_story("S")
        self.store.append_message(story["id"], "user", "Earlier")
        self.fake.error = OllamaConnectionError("Could not connect to Ollama")

        response = self.send(story["id"], "Hello")

        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(response.json()["detail"], "Could not connect to Ollama")
        self.assertEqual(self.messages_in_db(story["id"]), [("user", "Earlier")])

    def test_ollama_error_returns_502_with_detail_and_saves_nothing(self) -> None:
        story = self.create_story("S")
        self.fake.error = OllamaError(
            "Ollama returned HTTP 500: CUDA error: too many resources requested"
        )

        response = self.send(story["id"], "Hello")

        self.assertEqual(response.status_code, 502, response.text)
        self.assertIn("CUDA error", response.json()["detail"])
        self.assertEqual(self.messages_in_db(story["id"]), [])

    def test_blank_reply_returns_502_and_saves_nothing(self) -> None:
        story = self.create_story("S")
        self.fake.reply = "   "

        response = self.send(story["id"], "Hello")

        self.assertEqual(response.status_code, 502, response.text)
        self.assertEqual(self.messages_in_db(story["id"]), [])

    def test_story_can_continue_after_failure(self) -> None:
        story = self.create_story("S")
        self.fake.error = OllamaError("boom")
        self.assertEqual(self.send(story["id"], "Hello").status_code, 502)

        self.fake.error = None
        self.fake.reply = "Recovered"
        response = self.send(story["id"], "Hello again")
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(
            self.messages_in_db(story["id"]),
            [("user", "Hello again"), ("assistant", "Recovered")],
        )
        contents = [m["content"] for m in self.fake.chat_calls[-1]["messages"]]
        self.assertNotIn("Hello", contents)


# ---------------------------------------------------------------------------
# Rollback route
# ---------------------------------------------------------------------------


class RollbackRouteTests(ChatUiTestCase):
    def build_story(self) -> tuple[dict, list]:
        story = self.create_story("Hollow")
        msgs = [
            self.store.append_message(story["id"], "user", "One"),
            self.store.append_message(story["id"], "assistant", "Two"),
            self.store.append_message(story["id"], "user", "Three"),
            self.store.append_message(story["id"], "assistant", "Four"),
        ]
        return story, msgs

    def test_rollback_truncates_later_messages(self) -> None:
        story, msgs = self.build_story()
        response = self.client.post(
            f"/api/stories/{story['id']}/rollback", json={"message_id": msgs[1].id}
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(set(data), {"story", "messages"})
        self.assertEqual(data["story"]["id"], story["id"])
        self.assertEqual(
            [(m["id"], m["content"]) for m in data["messages"]],
            [(msgs[0].id, "One"), (msgs[1].id, "Two")],
        )
        self.assertEqual(
            self.messages_in_db(story["id"]),
            [("user", "One"), ("assistant", "Two")],
        )

    def test_rollback_to_latest_message_changes_nothing(self) -> None:
        story, msgs = self.build_story()
        response = self.client.post(
            f"/api/stories/{story['id']}/rollback", json={"message_id": msgs[3].id}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()["messages"]), 4)

    def test_chat_continues_after_rollback(self) -> None:
        story, msgs = self.build_story()
        self.client.post(
            f"/api/stories/{story['id']}/rollback", json={"message_id": msgs[0].id}
        )
        self.fake.reply = "New two"
        self.assertEqual(self.send(story["id"], "New path").status_code, 201)
        self.assertEqual(
            self.messages_in_db(story["id"]),
            [("user", "One"), ("user", "New path"), ("assistant", "New two")],
        )

    def test_missing_story_returns_404(self) -> None:
        response = self.client.post(
            "/api/stories/9999/rollback", json={"message_id": 1}
        )
        self.assertEqual(response.status_code, 404)

    def test_missing_message_returns_404(self) -> None:
        story, _ = self.build_story()
        response = self.client.post(
            f"/api/stories/{story['id']}/rollback", json={"message_id": 9999}
        )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(len(self.messages_in_db(story["id"])), 4)

    def test_message_from_other_story_returns_404(self) -> None:
        story, _ = self.build_story()
        other, other_msgs = self.build_story()
        response = self.client.post(
            f"/api/stories/{story['id']}/rollback",
            json={"message_id": other_msgs[0].id},
        )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(len(self.messages_in_db(story["id"])), 4)
        self.assertEqual(len(self.messages_in_db(other["id"])), 4)


# ---------------------------------------------------------------------------
# Static UI and offline checks
# ---------------------------------------------------------------------------

REQUIRED_IDS = (
    "story-list",
    "new-story-button",
    "new-story-form",
    "story-title-input",
    "setup-prompt-input",
    "visual-style-select",
    "model-select",
    "delete-story-button",
    "chat-transcript",
    "message-input",
    "send-button",
    "error-banner",
)

EXTERNAL_MARKERS = (
    "http://",
    "https://",
    "//cdn.",
    "fonts.googleapis.com",
    "fonts.gstatic.com",
    "unpkg.com",
    "jsdelivr",
    "cdnjs",
)


class StaticUiTests(ChatUiTestCase):
    def test_index_keeps_baseline_shell(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/html"))
        html = response.text
        self.assertIn("Jiraiya Sense", html)
        self.assertIn('name="viewport"', html)
        self.assertIn("width=device-width", html)
        self.assertIn("color-scheme: dark", html)
        self.assertIn("/api/health", html)

    def test_index_has_mobile_viewport_with_safe_area(self) -> None:
        html = self.client.get("/").text
        self.assertIn("viewport-fit=cover", html)

    def test_index_loads_local_css_and_js(self) -> None:
        html = self.client.get("/").text
        self.assertIn('href="/static/styles.css"', html)
        self.assertIn('src="/static/app.js"', html)

    def test_index_has_story_chat_and_composer_hooks(self) -> None:
        html = self.client.get("/").text
        for element_id in REQUIRED_IDS:
            with self.subTest(element_id=element_id):
                self.assertIn(f'id="{element_id}"', html)

    def test_index_composer_uses_textarea(self) -> None:
        html = self.client.get("/").text
        self.assertIn("<textarea", html)
        self.assertIn('id="message-input"', html)

    def test_static_css_is_served(self) -> None:
        response = self.client.get("/static/styles.css")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/css", response.headers["content-type"])

    def test_static_js_is_served(self) -> None:
        response = self.client.get("/static/app.js")
        self.assertEqual(response.status_code, 200)
        self.assertIn("javascript", response.headers["content-type"])

    def test_css_is_mobile_first_dark_with_safe_area(self) -> None:
        css = self.client.get("/static/styles.css").text
        self.assertIn("color-scheme: dark", css)
        self.assertIn("safe-area-inset", css)
        self.assertIn("@media", css)

    def test_js_calls_story_model_and_rollback_apis(self) -> None:
        js = self.client.get("/static/app.js").text
        self.assertIn("/api/stories", js)
        self.assertIn("/api/models", js)
        self.assertIn("/messages", js)
        self.assertIn("/rollback", js)
        self.assertIn("confirm(", js)

    def test_js_falls_back_to_first_installed_model(self) -> None:
        js = self.client.get("/static/app.js").text
        self.assertIn("preferredModel", js)
        load_models = js.split("async function loadModels()", 1)[1]
        load_models = load_models.split("async function createStory(", 1)[0]
        # Without a configured default, the first installed model is preferred.
        self.assertRegex(
            load_models,
            r"data\.models\.includes\(data\.default_model\)"
            r"[\s\S]*?data\.models\.length\s*>\s*0"
            r"[\s\S]*?state\.preferredModel\s*=\s*data\.models\[0\]",
        )
        self.assertRegex(
            load_models,
            r"elements\.modelSelect\.value\s*=\s*state\.preferredModel",
        )
        # The preferred model is restored after the new-story form resets.
        create_story = js.split("async function createStory(", 1)[1]
        create_story = create_story.split("async function deleteStory(", 1)[0]
        self.assertRegex(
            create_story,
            r"elements\.newStoryForm\.reset\(\);"
            r"[\s\S]*?elements\.modelSelect\.value\s*=\s*state\.preferredModel",
        )

    def test_js_renders_text_safely(self) -> None:
        js = self.client.get("/static/app.js").text
        self.assertIn("textContent", js)

    def test_ui_files_have_no_external_urls(self) -> None:
        for name in ("index.html", "styles.css", "app.js"):
            path = STATIC_DIR / name
            self.assertTrue(path.is_file(), f"{name} is missing")
            text = path.read_text(encoding="utf-8").lower()
            for marker in EXTERNAL_MARKERS:
                with self.subTest(file=name, marker=marker):
                    self.assertNotIn(marker, text)


if __name__ == "__main__":
    unittest.main()
