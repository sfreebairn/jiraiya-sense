"""Tests for editing chat messages (storage, API, and frontend hooks)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.ollama import OllamaError
from app.main import create_app
from app.storage import MessageNotFoundError, StoryNotFoundError, StoryStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        name = ""
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.starts_with("event:") if hasattr(line, "starts_with") else line.startswith("event:"):
                name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].lstrip())
        if name and data_lines:
            events.append((name, json.loads("\n".join(data_lines))))
    return events


class FakeOllamaClient:
    def __init__(self, reply: str = "Noted.", chunks: list[str] | None = None) -> None:
        self.reply = reply
        self.chunks = list(chunks) if chunks is not None else ["Fresh ", "narrator ", "reply."]
        self.stream_error: Exception | None = None
        self.chat_calls: list[dict] = []
        self.stream_calls: list[dict] = []

    def list_models(self) -> list[str]:
        return ["test-model"]

    def chat(self, model: str, messages: list[dict], options=None, format=None) -> str:
        self.chat_calls.append({"model": model, "messages": list(messages)})
        return self.reply

    def chat_stream(self, model: str, messages: list[dict], options=None):
        self.stream_calls.append({"model": model, "messages": list(messages)})
        if self.stream_error is not None:
            raise self.stream_error
        for chunk in self.chunks:
            yield chunk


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

    def test_edit_message_and_append_reply_rolls_back_later_messages(self) -> None:
        u1 = self.store.append_message(self.story.id, "user", "First move.")
        self.store.append_message(self.story.id, "assistant", "Old reply 1.")
        self.store.append_message(self.story.id, "user", "Second move.")
        self.store.append_message(self.story.id, "assistant", "Old reply 2.")

        edited, reply = self.store.edit_message_and_append_reply(
            self.story.id, u1.id, "Better first move.", "New reply 1."
        )
        self.assertEqual(edited.id, u1.id)
        self.assertEqual(edited.content, "Better first move.")
        self.assertEqual(reply.role, "assistant")
        self.assertEqual(reply.content, "New reply 1.")

        remaining = self.store.list_messages(self.story.id)
        self.assertEqual(
            [(m.role, m.content) for m in remaining],
            [
                ("assistant", "Original reply."),
                ("user", "Better first move."),
                ("assistant", "New reply 1."),
            ],
        )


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

    def test_edit_stream_rolls_back_and_resubmits_user_message(self) -> None:
        # Add a later turn that must be rolled back and excluded from the LLM prompt.
        self.store.append_message(self.story.id, "user", "Later turn to drop.")
        self.store.append_message(self.story.id, "assistant", "Later reply to drop.")

        response = self.client.post(
            f"/api/stories/{self.story.id}/messages/{self.user_msg.id}/edit/stream",
            json={"content": "I climb the lighthouse stairs."},
        )
        self.assertEqual(response.status_code, 200, response.text)
        events = parse_sse(response.text)
        deltas = [data["content"] for name, data in events if name == "delta"]
        self.assertEqual("".join(deltas), "Fresh narrator reply.")
        done_events = [data for name, data in events if name == "done"]
        self.assertEqual(len(done_events), 1)
        done = done_events[0]
        self.assertEqual(done["user_message"]["content"], "I climb the lighthouse stairs.")
        self.assertEqual(done["assistant_message"]["content"], "Fresh narrator reply.")
        self.assertEqual(
            [(m["role"], m["content"]) for m in done["messages"]],
            [
                ("user", "I climb the lighthouse stairs."),
                ("assistant", "Fresh narrator reply."),
            ],
        )

        # Prompt sent to Ollama must NOT include rolled-back messages.
        sent = self.ollama.stream_calls[-1]["messages"]
        sent_text = "\n".join(m["content"] for m in sent)
        self.assertIn("I climb the lighthouse stairs.", sent_text)
        self.assertNotIn("I walk to the pier.", sent_text)
        self.assertNotIn("Fog hangs over the water.", sent_text)
        self.assertNotIn("Later turn to drop.", sent_text)

    def test_edit_stream_rejects_assistant_message_and_preserves_db_on_error(self) -> None:
        # Assistant message cannot be resubmitted via /edit/stream.
        bad = self.client.post(
            f"/api/stories/{self.story.id}/messages/{self.assistant_msg.id}/edit/stream",
            json={"content": "New narrator text."},
        )
        self.assertEqual(bad.status_code, 400)

        # Ollama error must emit an SSE error event and leave all messages intact.
        self.ollama.stream_error = OllamaError("model crashed")
        err_resp = self.client.post(
            f"/api/stories/{self.story.id}/messages/{self.user_msg.id}/edit/stream",
            json={"content": "Try something else."},
        )
        self.assertEqual(err_resp.status_code, 200)
        events = parse_sse(err_resp.text)
        self.assertEqual(events[-1][0], "error")
        self.assertIn("model crashed", events[-1][1]["detail"])
        persisted = self.store.list_messages(self.story.id)
        self.assertEqual(
            [m.content for m in persisted],
            ["I walk to the pier.", "Fog hangs over the water."],
        )


class MessageEditFrontendTests(unittest.TestCase):
    def test_frontend_hooks_and_styles(self) -> None:
        js = (REPO_ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
        css = (REPO_ROOT / "app" / "static" / "styles.css").read_text(encoding="utf-8")
        self.assertIn("edit-message-button", js)
        self.assertIn("message-edit-form", js)
        self.assertIn("message-edit-input", js)
        self.assertIn('method: "PATCH"', js)
        self.assertIn("/edit/stream", js)
        self.assertIn("Save & resubmit", js)
        self.assertIn("syncMessageEditButtons", js)
        self.assertNotIn("innerHTML", js)
        self.assertIn(".edit-message-button", css)
        self.assertIn(".message-edit-form", css)
        self.assertIn(".message-edit-input", css)


if __name__ == "__main__":
    unittest.main()
