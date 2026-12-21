"""Tests for editing chat messages (storage, API, and frontend hooks)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.storage import MessageNotFoundError, StoryNotFoundError, StoryStore

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakeOllamaClient:
    def __init__(self, reply: str = "Noted.") -> None:
        self.reply = reply
        self.chat_calls: list[dict] = []

    def list_models(self) -> list[str]:
        return ["test-model"]

    def chat(self, model: str, messages: list[dict], options=None, format=None) -> str:
        self.chat_calls.append({"model": model, "messages": list(messages)})
        return self.reply


class MessageEditStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = StoryStore(Path(self._tmp.name) / "jiraiya_sense.db")
        self.story = self.store.create_story("Harbour Tale", model="test-model")
        self.msg = self.store.append_message(self.story.id, "assistant", "Original reply.")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_update_message_updates_content_and_preserves_image_metadata(self) -> None:
        self.store.set_message_image(
            self.story.id,
            self.msg.id,
            "story_1_msg_1_deadbeef.png",
            image_prompt="watercolor pier",
            image_references="Elara, Orsimer",
        )
        updated = self.store.update_message(self.story.id, self.msg.id, "Edited reply.")
        self.assertEqual(updated.content, "Edited reply.")
        self.assertEqual(updated.role, "assistant")
        self.assertEqual(updated.image_path, "story_1_msg_1_deadbeef.png")
        self.assertEqual(updated.image_prompt, "watercolor pier")
        self.assertEqual(updated.image_references, "Elara, Orsimer")

        persisted = self.store.list_messages(self.story.id)[0]
        self.assertEqual(persisted.content, "Edited reply.")

    def test_update_message_rejects_blank_content(self) -> None:
        with self.assertRaises(ValueError):
            self.store.update_message(self.story.id, self.msg.id, "   \n\t ")

    def test_update_message_missing_story_or_message_raises(self) -> None:
        with self.assertRaises(StoryNotFoundError):
            self.store.update_message(9999, self.msg.id, "Edited")
        with self.assertRaises(MessageNotFoundError):
            self.store.update_message(self.story.id, 9999, "Edited")
        other = self.store.create_story("Other Story")
        with self.assertRaises(MessageNotFoundError):
            self.store.update_message(other.id, self.msg.id, "Cross-story edit")


class MessageEditApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        settings = Settings(
            db_path=str(tmp / "jiraiya_sense.db"),
            data_dir=str(tmp),
            images_dir=str(tmp / "images"),
            ollama_model="test-model",
        )
        self.ollama = FakeOllamaClient()
        self.app = create_app(settings=settings, ollama_client=self.ollama)
        self.store = self.app.state.story_store
        self.client = TestClient(self.app)
        self.story = self.store.create_story("Harbour Tale", model="test-model")
        self.user_msg = self.store.append_message(self.story.id, "user", "I walk to the pier.")
        self.assistant_msg = self.store.append_message(
            self.story.id, "assistant", "Fog hangs over the water."
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_patch_edits_user_and_assistant_messages(self) -> None:
        r1 = self.client.patch(
            f"/api/stories/{self.story.id}/messages/{self.user_msg.id}",
            json={"content": "I run to the lighthouse."},
        )
        self.assertEqual(r1.status_code, 200, r1.text)
        self.assertEqual(r1.json()["message"]["content"], "I run to the lighthouse.")

        r2 = self.client.patch(
            f"/api/stories/{self.story.id}/messages/{self.assistant_msg.id}",
            json={"content": "Storm waves crash against the rocks."},
        )
        self.assertEqual(r2.status_code, 200, r2.text)
        self.assertEqual(r2.json()["message"]["content"], "Storm waves crash against the rocks.")

        story_data = self.client.get(f"/api/stories/{self.story.id}").json()
        self.assertEqual(
            [m["content"] for m in story_data["messages"]],
            ["I run to the lighthouse.", "Storm waves crash against the rocks."],
        )

    def test_edited_message_feeds_into_next_chat_turn(self) -> None:
        self.client.patch(
            f"/api/stories/{self.story.id}/messages/{self.assistant_msg.id}",
            json={"content": "Elara hands you a glowing sapphire amulet."},
        )
        response = self.client.post(
            f"/api/stories/{self.story.id}/messages",
            json={"content": "I inspect the amulet."},
        )
        self.assertEqual(response.status_code, 201, response.text)
        sent = self.ollama.chat_calls[-1]["messages"]
        self.assertTrue(
            any("glowing sapphire amulet" in m["content"] for m in sent),
            sent,
        )
        self.assertFalse(
            any("Fog hangs over the water." in m["content"] for m in sent),
            sent,
        )

    def test_patch_blank_content_returns_400(self) -> None:
        response = self.client.patch(
            f"/api/stories/{self.story.id}/messages/{self.assistant_msg.id}",
            json={"content": "   "},
        )
        self.assertEqual(response.status_code, 400)

    def test_patch_unknown_story_or_message_returns_404(self) -> None:
        self.assertEqual(
            self.client.patch(
                f"/api/stories/9999/messages/{self.assistant_msg.id}",
                json={"content": "Hello"},
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.patch(
                f"/api/stories/{self.story.id}/messages/9999",
                json={"content": "Hello"},
            ).status_code,
            404,
        )


class MessageEditFrontendTests(unittest.TestCase):
    def test_frontend_hooks_and_styles(self) -> None:
        js = (REPO_ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
        css = (REPO_ROOT / "app" / "static" / "styles.css").read_text(encoding="utf-8")
        self.assertIn("edit-message-button", js)
        self.assertIn("message-edit-form", js)
        self.assertIn("message-edit-input", js)
        self.assertIn('method: "PATCH"', js)
        self.assertNotIn("innerHTML", js)
        self.assertIn(".edit-message-button", css)
        self.assertIn(".message-edit-form", css)
        self.assertIn(".message-edit-input", css)


if __name__ == "__main__":
    unittest.main()
