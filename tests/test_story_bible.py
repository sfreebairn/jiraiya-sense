"""TDD tests for Spec 14: Story Bible, consolidated generator, and auto-memory cast fix."""

from __future__ import annotations

import json
import random
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.ollama import OllamaError
from app.main import create_app
from app.prompts import build_auto_memory_messages, build_story_messages
from app.storage import StoryStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_story_bible_module():
    import importlib

    return importlib.import_module("app.story_bible")


class FakeOllamaClient:
    def __init__(self, replies: list[str] | None = None, chunks: list[str] | None = None) -> None:
        self.replies = list(replies) if replies is not None else ['{"advance": false}']
        self.chunks = list(chunks) if chunks is not None else ["The story ", "continues."]
        self.chat_calls: list[dict] = []
        self.stream_calls: list[dict] = []
        self.raise_on_chat: Exception | None = None

    def list_models(self) -> list[str]:
        return ["test-model"]

    def chat(self, model: str, messages: list[dict], options=None, format=None) -> str:
        self.chat_calls.append(
            {"model": model, "messages": list(messages), "format": format, "options": options}
        )
        if self.raise_on_chat is not None:
            raise self.raise_on_chat
        if len(self.replies) > 1:
            return self.replies.pop(0)
        return self.replies[0]

    def chat_stream(self, model: str, messages: list[dict], options=None):
        self.stream_calls.append({"model": model, "messages": list(messages)})
        for chunk in self.chunks:
            yield chunk


# ---------------------------------------------------------------------------
# Part A: Story Bible model, 1-in-7 selection, prompt rendering, SQLite
# ---------------------------------------------------------------------------


class StoryBibleModelTests(unittest.TestCase):
    def test_default_is_empty_freeform(self) -> None:
        sb = load_story_bible_module()
        bible = sb.StoryBible()
        self.assertEqual(bible.structure_mode, sb.NarrativeStructure.FREEFORM)
        self.assertEqual(bible.acts, [])
        self.assertIsNone(bible.current_act)
        self.assertTrue(bible.is_empty())
        self.assertEqual(sb.render_story_bible_prompt(bible), "")

    def test_three_act_and_kishotenketsu_defaults(self) -> None:
        sb = load_story_bible_module()
        three = sb.StoryBible(structure_mode=sb.NarrativeStructure.THREE_ACT)
        self.assertEqual([a.key for a in three.acts], ["setup", "confrontation", "resolution"])
        self.assertEqual(three.current_act, "setup")

        kisho = sb.StoryBible(structure_mode=sb.NarrativeStructure.KISHOTENKETSU)
        self.assertEqual([a.key for a in kisho.acts], ["ki", "sho", "ten", "ketsu"])
        self.assertEqual(kisho.current_act, "ki")

    def test_choose_auto_structure_picks_kishotenketsu_one_in_seven(self) -> None:
        sb = load_story_bible_module()
        rng = random.Random(42)
        picks = [sb.choose_auto_structure(rng=rng) for _ in range(7000)]
        k_ratio = picks.count(sb.NarrativeStructure.KISHOTENKETSU) / len(picks)
        t_ratio = picks.count(sb.NarrativeStructure.THREE_ACT) / len(picks)
        self.assertAlmostEqual(k_ratio, 1 / 7, delta=0.02)
        self.assertAlmostEqual(t_ratio, 6 / 7, delta=0.02)

    def test_render_prompt_is_compact_and_non_railroading(self) -> None:
        sb = load_story_bible_module()
        bible = sb.StoryBible(
            premise="Magic is fading from the coastal kingdoms.",
            structure_mode=sb.NarrativeStructure.KISHOTENKETSU,
            world_rules=[
                sb.WorldRule("No one can resurrect the dead.", hard_constraint=True),
                sb.WorldRule("Storms grow fiercer near the old tower.", hard_constraint=False),
            ],
        )
        rendered = sb.render_story_bible_prompt(bible)
        self.assertIn("STORY BIBLE", rendered)
        self.assertIn("kishotenketsu", rendered.lower())
        self.assertIn("Ki", rendered)
        self.assertIn("No one can resurrect the dead.", rendered)
        self.assertIn("Storms grow fiercer near the old tower.", rendered)
        self.assertIn("railroad", rendered.lower())
        # Must stay lean and NOT duplicate Characters or Story memory sections.
        self.assertNotIn("Characters:", rendered)
        self.assertNotIn("Story memories:", rendered)

    def test_existing_sqlite_db_migrates_with_blank_story_bible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE stories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    setup_prompt TEXT NOT NULL DEFAULT '',
                    story_memory TEXT NOT NULL DEFAULT '',
                    style TEXT NOT NULL DEFAULT 'photorealistic',
                    model TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO stories (title, created_at, updated_at)
                VALUES ('Legacy Story', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
                """
            )
            conn.commit()
            conn.close()

            store = StoryStore(db_path)
            story = store.get_story(1)
            self.assertEqual(story.story_bible, "")


# ---------------------------------------------------------------------------
# Parts B, C, D: API, 1-in-7 generator, seamless act progression, auto-memory
# ---------------------------------------------------------------------------


class StoryBibleApiTests(unittest.TestCase):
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

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_manual_story_with_blank_structure_is_freeform(self) -> None:
        response = self.client.post(
            "/api/stories",
            json={"title": "Open World", "setup_prompt": "A quiet seaside town."},
        )
        self.assertEqual(response.status_code, 201, response.text)
        story = response.json()["story"]
        self.assertNotIn("story_bible", story)
        bible = self.client.get(f"/api/stories/{story['id']}/story-bible").json()["story_bible"]
        self.assertEqual(bible["structure_mode"], "freeform")
        self.assertEqual(bible["acts"], [])
        self.assertIsNone(bible["current_act"])

    def test_manual_story_with_explicit_structure_initializes_acts(self) -> None:
        response = self.client.post(
            "/api/stories",
            json={"title": "Three Act Quest", "structure_mode": "three_act"},
        )
        self.assertEqual(response.status_code, 201, response.text)
        bible = response.json()["story"]["story_bible"]
        self.assertEqual(bible["structure_mode"], "three_act")
        self.assertEqual([a["key"] for a in bible["acts"]], ["setup", "confrontation", "resolution"])
        self.assertEqual(bible["current_act"], "setup")

    def test_put_and_get_story_bible_injects_into_chat_prompt(self) -> None:
        story_id = self.client.post("/api/stories", json={"title": "Arc Story"}).json()["story"]["id"]
        put_resp = self.client.put(
            f"/api/stories/{story_id}/story-bible",
            json={
                "premise": "A clockwork city running out of steam.",
                "structure_mode": "three_act",
                "world_rules": [
                    {"text": "Brass keys never rust.", "hard_constraint": True},
                ],
            },
        )
        self.assertEqual(put_resp.status_code, 200, put_resp.text)
        bible = put_resp.json()["story_bible"]
        self.assertEqual(bible["structure_mode"], "three_act")
        self.assertEqual(bible["current_act"], "setup")
        self.assertEqual(bible["world_rules"][0]["text"], "Brass keys never rust.")

        get_resp = self.client.get(f"/api/stories/{story_id}/story-bible")
        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(get_resp.json()["story_bible"]["premise"], "A clockwork city running out of steam.")

        story_obj = self.store.get_story(story_id)
        messages = build_story_messages(self.store, story_obj, "I inspect the gate.")
        system_prompt = messages[0]["content"]
        self.assertIn("STORY BIBLE", system_prompt)
        self.assertIn("Brass keys never rust.", system_prompt)
        self.assertIn("Current act: Setup", system_prompt)

    def test_surprise_generation_creates_story_bible_using_auto_structure(self) -> None:
        sb = load_story_bible_module()
        story_reply = json.dumps(
            {
                "title": "Lantern of Ki",
                "setup_prompt": "A mountain village prepares for the autumn festival.",
                "story_memory": "Festival lanterns are being hung.",
                "visual_style": "watercolor",
                "characters": [{"name": "Sora", "notes": "lantern maker", "appearance": "indigo kimono"}],
                "opening_message": "Paper lanterns sway in the mountain breeze.",
                "story_bible": {
                    "premise": "A quiet festival reveals an unexpected bond with the spirits.",
                    "acts": [
                        {"key": "ki", "name": "Ki", "goal": "Settle into the village festival."},
                        {"key": "sho", "name": "Sho", "goal": "Help Sora craft the main lantern."},
                        {"key": "ten", "name": "Ten", "goal": "A spirit lantern answers with a forgotten memory."},
                        {"key": "ketsu", "name": "Ketsu", "goal": "Reconcile the village with the mountain spirit."},
                    ],
                    "world_rules": [
                        {"text": "Spirits only appear by candlelight.", "hard_constraint": True}
                    ],
                },
            }
        )
        self.ollama.replies = [story_reply]
        with mock.patch.object(
            sb, "choose_auto_structure", return_value=sb.NarrativeStructure.KISHOTENKETSU
        ):
            response = self.client.post("/api/stories/surprise", json={})
        self.assertEqual(response.status_code, 201, response.text)
        data = response.json()
        bible = data["story"]["story_bible"]
        self.assertEqual(bible["structure_mode"], "kishotenketsu")
        self.assertEqual(bible["current_act"], "ki")
        self.assertEqual([a["key"] for a in bible["acts"]], ["ki", "sho", "ten", "ketsu"])
        self.assertEqual(bible["world_rules"][0]["text"], "Spirits only appear by candlelight.")

    def test_generate_story_bible_endpoint_for_existing_story(self) -> None:
        story_id = self.client.post(
            "/api/stories",
            json={"title": "Existing Story", "setup_prompt": "A desert caravan crosses glass dunes."},
        ).json()["story"]["id"]
        self.ollama.replies = [
            json.dumps(
                {
                    "premise": "Survive the crossing and uncover the buried oasis.",
                    "acts": [
                        {"key": "setup", "name": "Setup", "goal": "Join the caravan before sundown."},
                        {"key": "confrontation", "name": "Confrontation", "goal": "Navigate the glass storm."},
                        {"key": "resolution", "name": "Resolution", "goal": "Reach the hidden oasis."},
                    ],
                    "world_rules": [
                        {"text": "Water cannot be conjured from nothing.", "hard_constraint": True}
                    ],
                }
            )
        ]
        response = self.client.post(
            f"/api/stories/{story_id}/story-bible/generate",
            json={"structure_mode": "three_act"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        bible = response.json()["story_bible"]
        self.assertEqual(bible["structure_mode"], "three_act")
        self.assertEqual(bible["current_act"], "setup")
        self.assertEqual(bible["acts"][0]["goal"], "Join the caravan before sundown.")

    def test_seamless_act_advancement_on_every_third_assistant_turn(self) -> None:
        story_id = self.client.post(
            "/api/stories",
            json={"title": "Flowing Arc", "structure_mode": "three_act"},
        ).json()["story"]["id"]

        # Turn 1 and Turn 2: no act-check call yet.
        self.ollama.replies = ["Reply 1", "Reply 2"]
        r1 = self.client.post(f"/api/stories/{story_id}/messages", json={"content": "Move 1"})
        r2 = self.client.post(f"/api/stories/{story_id}/messages", json={"content": "Move 2"})
        self.assertEqual(r1.status_code, 201)
        self.assertEqual(r2.status_code, 201)
        self.assertEqual(r2.json()["story"]["story_bible"]["current_act"], "setup")
        self.assertEqual(len(self.ollama.chat_calls), 2)

        # Turn 3: assistant_count == 3 triggers silent act check; model says advance=true.
        self.ollama.replies = ["Reply 3", '{"advance": true}']
        r3 = self.client.post(f"/api/stories/{story_id}/messages", json={"content": "Move 3"})
        self.assertEqual(r3.status_code, 201)
        self.assertEqual(r3.json()["story"]["story_bible"]["current_act"], "confrontation")
        self.assertEqual(len(self.ollama.chat_calls), 4)

    def test_seamless_act_advancement_on_auto_memory_and_creates_new_named_characters(self) -> None:
        story_id = self.client.post(
            "/api/stories",
            json={
                "title": "Harbour Mystery",
                "structure_mode": "three_act",
                "characters": [{"name": "Old Bram", "appearance": "yellow raincoat", "notes": "sailor"}],
            },
        ).json()["story"]["id"]
        self.store.append_message(
            story_id,
            "assistant",
            "Old Bram introduces you to Captain Vex, a scarred smuggler wearing a crimson coat.",
        )

        # Verify prompt explicitly asks to extract newly introduced named characters.
        auto_msgs = build_auto_memory_messages(
            self.store.get_story(story_id),
            self.store.list_characters(story_id),
            self.store.list_messages(story_id),
        )
        self.assertRegex(
            auto_msgs[0]["content"].lower(),
            r"new(?:ly)?\s+(?:named|introduced)\s+characters|add\s+(?:a\s+)?new\s+(?:entry|object)",
        )

        # Auto-memory reply includes the new character (with null notes to test resilience)
        # followed by act check returning advance=true.
        self.ollama.replies = [
            json.dumps(
                {
                    "story_memory": "Met Captain Vex at the harbour.",
                    "characters": [
                        {"name": "Old Bram", "notes": "sailor", "appearance": "yellow raincoat"},
                        {"name": "Captain Vex", "notes": None, "appearance": "scarred, crimson coat"},
                    ],
                }
            ),
            '{"advance": true}',
        ]
        response = self.client.post(f"/api/stories/{story_id}/auto-memory", json={})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        names = [c["name"] for c in data["characters"]]
        self.assertIn("Old Bram", names)
        self.assertIn("Captain Vex", names)
        self.assertEqual(data["story"]["story_bible"]["current_act"], "confrontation")


# ---------------------------------------------------------------------------
# Part E: Mobile-first Story Bible UI & removed Surprise me button
# ---------------------------------------------------------------------------


class StoryBibleUiTests(unittest.TestCase):
    def html(self) -> str:
        return (REPO_ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")

    def js(self) -> str:
        return (REPO_ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")

    def css(self) -> str:
        return (REPO_ROOT / "app" / "static" / "styles.css").read_text(encoding="utf-8")

    def test_standalone_surprise_button_removed_and_structure_selector_present(self) -> None:
        html = self.html()
        self.assertNotIn('id="surprise-story-button"', html)
        self.assertIn('id="surprise-concept-button"', html)
        self.assertIn('id="story-structure-select"', html)

    def test_story_bible_drawer_contains_memory_and_cast_with_no_advance_button(self) -> None:
        html = self.html()
        js = self.js()
        self.assertIn('id="story-details-button"', html)
        self.assertIn("Story Bible", html)
        self.assertIn("Memory &amp; Cast", html)
        self.assertIn('id="story-bible-section"', html)
        self.assertIn('id="story-bible-act-list"', html)
        self.assertIn('id="generate-story-bible-button"', html)
        # No manual advance-act button in HTML or JS.
        self.assertNotRegex(html.lower(), r"advance[-_\s]act|next\s+act")
        self.assertNotRegex(js.lower(), r"advance[-_\s]act|next\s+act")
        self.assertNotIn("innerHTML", js)

    def test_mobile_tab_styles_present(self) -> None:
        css = self.css()
        self.assertIn(".story-bible-tabs", css)
        self.assertIn(".story-act-item.is-current", css)


if __name__ == "__main__":
    unittest.main()
