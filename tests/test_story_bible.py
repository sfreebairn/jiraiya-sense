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

    def unload_model(self, model: str) -> None:
        return None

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

    def test_parse_generated_story_bible_accepts_flexible_act_shapes_and_prompts_concrete_goals(self) -> None:
        sb = load_story_bible_module()
        # Dict-keyed acts should be preserved instead of falling back to generic boilerplate.
        dict_bible = sb.parse_generated_story_bible(
            {
                "premise": "A missing relic in the harbour.",
                "acts": {
                    "setup": "Track down Old Bram at the foggy dock before midnight.",
                    "confrontation": "Steal the brass compass back from Captain Vex's sloop.",
                    "resolution": "Return the compass to the lighthouse keeper before the storm hits.",
                },
            },
            structure_mode=sb.NarrativeStructure.THREE_ACT,
        )
        self.assertIn("Old Bram", dict_bible.acts[0].goal)
        self.assertIn("Captain Vex", dict_bible.acts[1].goal)
        self.assertIn("lighthouse keeper", dict_bible.acts[2].goal)

        # List of objects using 'description' or plain strings should also be preserved.
        alias_bible = sb.parse_generated_story_bible(
            {
                "acts": [
                    {"name": "Ki", "description": "Meet Sora at the paper lantern shop."},
                    "Walk through the bamboo grove as dusk falls.",
                    {"objective": "Discover the spirit fox hiding behind the shrine."},
                    "Share tea with the spirit and light the village lantern.",
                ]
            },
            structure_mode=sb.NarrativeStructure.KISHOTENKETSU,
        )
        self.assertIn("Sora", alias_bible.acts[0].goal)
        self.assertIn("bamboo grove", alias_bible.acts[1].goal)
        self.assertIn("spirit fox", alias_bible.acts[2].goal)
        self.assertIn("Share tea", alias_bible.acts[3].goal)

        # Generation prompts must explicitly require concrete story-specific goals.
        from types import SimpleNamespace
        story = SimpleNamespace(title="Harbour", setup_prompt="Foggy docks.", story_memory="")
        msgs = sb.build_story_bible_generation_messages(story, [], sb.NarrativeStructure.THREE_ACT)
        self.assertIn("concrete", msgs[0]["content"].lower())
        self.assertIn("generic", msgs[0]["content"].lower())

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

    def test_story_bibles_stay_strictly_isolated_between_stories(self) -> None:
        s1 = self.client.post("/api/stories", json={"title": "Story One"}).json()["story"]["id"]
        s2 = self.client.post("/api/stories", json={"title": "Story Two"}).json()["story"]["id"]
        self.client.put(
            f"/api/stories/{s1}/story-bible",
            json={
                "premise": "Only in Story One.",
                "structure_mode": "three_act",
                "world_rules": [{"text": "Rule One", "hard_constraint": True}],
            },
        )
        s2_story = self.client.get(f"/api/stories/{s2}").json()["story"]
        self.assertNotIn("story_bible", s2_story)
        s2_bible = self.client.get(f"/api/stories/{s2}/story-bible").json()["story_bible"]
        self.assertEqual(s2_bible["premise"], "")
        self.assertEqual(s2_bible["structure_mode"], "freeform")
        self.assertEqual(s2_bible["world_rules"], [])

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

    def test_reply_length_and_anti_timeskip_pacing_rules(self) -> None:
        story_id = self.client.post(
            "/api/stories",
            json={"title": "Dinner Scene", "structure_mode": "three_act"},
        ).json()["story"]["id"]
        self.ollama.replies = ["She sets the pot on the stove."]
        resp = self.client.post(
            f"/api/stories/{story_id}/messages",
            json={"content": "She hurried to make dinner.", "reply_length": "short"},
        )
        self.assertEqual(resp.status_code, 201, resp.text)
        call = self.ollama.chat_calls[-1]
        system = call["messages"][0]["content"].lower()
        self.assertIn("time-skip", system)
        self.assertIn("short", system)
        self.assertIsInstance(call["options"], dict)
        self.assertLessEqual(call["options"]["num_predict"], 250)

        # Detailed allows more tokens, while omitting reply_length leaves options None.
        self.client.post(
            f"/api/stories/{story_id}/messages",
            json={"content": "Describe the kitchen.", "reply_length": "detailed"},
        )
        self.assertGreaterEqual(self.ollama.chat_calls[-1]["options"]["num_predict"], 900)
        detailed_system = self.ollama.chat_calls[-1]["messages"][0]["content"].lower()
        self.assertIn("fourth wall", detailed_system)
        self.assertIn("4 to 6", detailed_system)

        # Short is sharply shorter than Detailed and names the player character in agency rule.
        player_story_id = self.client.post("/api/stories", json={"title": "Fae Book"}).json()["story"]["id"]
        self.store.add_character(player_story_id, "Orsimer", appearance="tall", role="Player")
        self.client.post(
            f"/api/stories/{player_story_id}/messages",
            json={"content": '"And?"', "reply_length": "short"},
        )
        short_call = self.ollama.chat_calls[-1]
        self.assertLessEqual(short_call["options"]["num_predict"], 180)
        short_system = short_call["messages"][0]["content"]
        self.assertIn("Orsimer is controlled exclusively by the player", short_system)
        self.assertIn("2 to 4 sentences", short_system)

        # Omitting reply_length leaves chat options None (third turn also runs act check).
        freeform_id = self.client.post("/api/stories", json={"title": "Free"}).json()["story"]["id"]
        self.client.post(
            f"/api/stories/{freeform_id}/messages",
            json={"content": "Next beat."},
        )
        self.assertIsNone(self.ollama.chat_calls[-1]["options"])

    def test_relationship_in_character_notes_matches_scene_cast_for_photo(self) -> None:
        from app.prompts import build_scene_image_prompt_messages, scene_cast_characters
        from types import SimpleNamespace

        kiki = SimpleNamespace(id=1, name="Kiki", appearance="black hair, school skirt", notes="student")
        mr_hunday = SimpleNamespace(
            id=2, name="Mr Hunday", appearance="grey hair, glasses, cardigan", notes="Kiki's dad"
        )
        other = SimpleNamespace(
            id=3, name="Orsimer", appearance="bald muscular man", notes="stranger from the train"
        )
        target = SimpleNamespace(id=10, role="assistant", content="Kiki and her dad sat down to eat dinner.")
        selected = scene_cast_characters([kiki, mr_hunday, other], target, [target])
        names = [c.name for c in selected]
        self.assertIn("Kiki", names)
        self.assertIn("Mr Hunday", names)
        self.assertNotIn("Orsimer", names)

        story = SimpleNamespace(style="photorealistic", setup_prompt="", story_memory="")
        prompt_msgs = build_scene_image_prompt_messages(story, [kiki, mr_hunday, other], [target], target)
        user_text = prompt_msgs[1]["content"]
        self.assertIn("Mr Hunday", user_text)
        self.assertIn("grey hair, glasses, cardigan", user_text)
        self.assertNotIn("Orsimer", user_text)

    def test_scene_image_prompt_prioritizes_scene_action_and_concise_appearances(self) -> None:
        from app.prompts import build_scene_image_prompt_messages
        from types import SimpleNamespace

        kiki = SimpleNamespace(
            id=1,
            name="Kiki",
            appearance="long dark hair, school skirt",
            notes="student",
            reference_image_path="portrait_kiki.png",
        )
        story = SimpleNamespace(style="photorealistic", setup_prompt="", story_memory="")
        target = SimpleNamespace(
            id=1,
            role="assistant",
            content="Kiki ladles steaming soup into bowls at the warm wooden kitchen table.",
        )
        msgs = build_scene_image_prompt_messages(story, [kiki], [target], target)
        system = msgs[0]["content"].lower()
        user = msgs[1]["content"].lower()
        self.assertIn("props", system)
        self.assertIn("interaction", system)
        self.assertIn("reference portrait", user)

    def test_global_story_preferences_saved_and_applied_to_generation_and_chat(self) -> None:
        put_resp = self.client.put(
            "/api/player-profile",
            json={
                "name": "Orsimer",
                "story_preferences": "Focus on mystery and adventure; no horror gore.",
            },
        )
        self.assertEqual(put_resp.status_code, 200, put_resp.text)
        profile = self.client.get("/api/player-profile").json()["player_profile"]
        self.assertEqual(
            profile["story_preferences"],
            "Focus on mystery and adventure; no horror gore.",
        )

        # Injected into Generate from concept (/api/stories/surprise).
        self.ollama.replies = [
            json.dumps(
                {
                    "title": "Sunlit Docks",
                    "setup_prompt": "A bright mystery.",
                    "story_memory": "",
                    "visual_style": "photorealistic",
                    "characters": [],
                    "opening_message": "Morning bells ring over the harbour.",
                }
            )
        ]
        surprise_resp = self.client.post("/api/stories/surprise", json={})
        self.assertEqual(surprise_resp.status_code, 201, surprise_resp.text)
        surprise_prompt = self.ollama.chat_calls[-1]["messages"][0]["content"]
        self.assertIn("Focus on mystery and adventure; no horror gore.", surprise_prompt)

        # Injected into story chat system prompt.
        story_id = surprise_resp.json()["story"]["id"]
        self.ollama.replies = ["The bells fade as footsteps approach."]
        self.client.post(
            f"/api/stories/{story_id}/messages",
            json={"content": "I listen closely.", "reply_length": "short"},
        )
        chat_system = self.ollama.chat_calls[-1]["messages"][0]["content"]
        self.assertIn("Focus on mystery and adventure; no horror gore.", chat_system)

    def test_portrait_generation_reports_live_image_progress(self) -> None:
        story_id = self.client.post("/api/stories", json={"title": "Portraits"}).json()["story"]["id"]
        char = self.store.add_character(story_id, "Elara", appearance="silver hair")
        seen_snapshots: list[dict] = []

        class ProgressComfy:
            def generate_image(self, positive_prompt, negative_prompt, progress_callback=None, **kwargs):
                seen_snapshots.append(self.app_progress.snapshot())
                if progress_callback:
                    progress_callback(12, 24)
                    seen_snapshots.append(self.app_progress.snapshot())
                return b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

            def free_memory(self):
                return True

        comfy = ProgressComfy()
        comfy.app_progress = self.app.state.image_progress
        self.app.state.comfyui_client = comfy

        resp = self.client.post(f"/api/stories/{story_id}/characters/{char.id}/portrait")
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertTrue(any(s["active"] and s["stage"] == "rendering" for s in seen_snapshots), seen_snapshots)
        self.assertTrue(any(s["step"] == 12 and s["total_steps"] == 24 for s in seen_snapshots), seen_snapshots)
        self.assertFalse(self.app.state.image_progress.snapshot()["active"])

    def test_chat_prompt_does_not_duplicate_premise_when_setup_prompt_present(self) -> None:
        story = self.store.create_story(
            "Combined Setup",
            setup_prompt="A lantern-lit harbour mystery where magic is taxed.",
        )
        self.client.put(
            f"/api/stories/{story.id}/story-bible",
            json={
                "premise": "A lantern-lit harbour mystery where magic is taxed.",
                "structure_mode": "three_act",
                "world_rules": [{"text": "No unregistered spells.", "hard_constraint": True}],
            },
        )
        self.ollama.replies = ["Fog drifts over the pier."]
        resp = self.client.post(
            f"/api/stories/{story.id}/messages",
            json={"content": "I check the dock ledger.", "reply_length": "short"},
        )
        self.assertEqual(resp.status_code, 201, resp.text)
        system = self.ollama.chat_calls[-1]["messages"][0]["content"]
        self.assertIn("A lantern-lit harbour mystery where magic is taxed.", system)
        self.assertNotIn("Premise:", system)
        self.assertIn("No unregistered spells.", system)

        # Backwards compatibility: if setup_prompt is blank, a legacy premise still renders.
        legacy = self.store.create_story("Legacy Premise Only", setup_prompt="")
        self.client.put(
            f"/api/stories/{legacy.id}/story-bible",
            json={
                "premise": "Legacy premise kept alive.",
                "structure_mode": "freeform",
            },
        )
        self.ollama.replies = ["The room is quiet."]
        resp2 = self.client.post(
            f"/api/stories/{legacy.id}/messages",
            json={"content": "I look around.", "reply_length": "short"},
        )
        self.assertEqual(resp2.status_code, 201, resp2.text)
        legacy_system = self.ollama.chat_calls[-1]["messages"][0]["content"]
        self.assertIn("Premise: Legacy premise kept alive.", legacy_system)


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

    def test_sidebar_form_open_reclaims_empty_state_and_topbar_space(self) -> None:
        js = self.js()
        css = self.css()
        self.assertIn("sidebar-form-open", js)
        self.assertIn(".app-shell.sidebar-form-open .story-sidebar", css)
        self.assertIn(".app-shell.sidebar-form-open .chat-panel", css)
        self.assertIn(".app-shell.sidebar-form-open .topbar", css)
        desktop_block = css[css.index("@media (min-width: 800px)") :]
        self.assertIn("max-height: none;", desktop_block)

    def test_reply_length_selector_in_composer(self) -> None:
        html = self.html()
        js = self.js()
        self.assertIn('id="reply-length-select"', html)
        self.assertIn("reply_length", js)

    def test_open_story_resets_story_bible_and_guards_stale_responses(self) -> None:
        js = self.js()
        open_start = js.index("async function openStory(")
        open_body = js[open_start : js.index("async function loadModels(", open_start)]
        self.assertIn("renderStoryBible()", open_body)
        self.assertIn("targetStoryId", js)

    def test_player_profile_has_story_preferences_input(self) -> None:
        html = self.html()
        js = self.js()
        self.assertIn('id="player-preferences-input"', html)
        self.assertIn("story_preferences", js)

    def test_portrait_generation_polls_progress_in_frontend(self) -> None:
        js = self.js()
        self.assertIn("startPortraitProgressPolling", js)

    def test_editing_post_and_story_bible_hide_composer_and_headers_for_mobile_space(self) -> None:
        js = self.js()
        css = self.css()
        self.assertIn("story-bible-open", js)
        self.assertIn("editing-message", js)
        self.assertIn(".app-shell.story-bible-open .composer", css)
        self.assertIn(".app-shell.editing-message .composer", css)
        self.assertIn(".app-shell.story-bible-open .story-details-panel", css)

    def test_premise_and_story_setup_combined_into_one_field(self) -> None:
        html = self.html()
        js = self.js()
        self.assertNotIn('id="story-bible-premise"', html)
        self.assertNotIn("story-bible-premise", js)
        self.assertIn("Story setup &amp; premise", html)
        self.assertIn('id="edit-setup-prompt"', html)


if __name__ == "__main__":
    unittest.main()
