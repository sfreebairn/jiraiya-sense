"""Tests for Story Bible structures and roleplay prompt integration."""

from __future__ import annotations

import json
import unittest

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.story_bible import (
    NarrativeStructure,
    StoryBible,
    build_story_bible_context,
    generate_story_bible,
)


class StoryBibleModelTests(unittest.TestCase):
    def test_defaults_to_three_act_structure_with_goals(self) -> None:
        bible = StoryBible()

        self.assertEqual(bible.structure_mode, NarrativeStructure.THREE_ACT)
        self.assertEqual([act.name for act in bible.acts], [
            "Setup",
            "Confrontation",
            "Resolution",
        ])
        self.assertTrue(all(act.goal.strip() for act in bible.acts))

    def test_loading_and_switching_structure_modes(self) -> None:
        bible = StoryBible.from_dict(
            {
                "premise": "A courier carries a forbidden map.",
                "structure_mode": "kishotenketsu",
                "current_act": "ten",
                "characters": [{"name": "Sera"}],
                "memories": ["The map is incomplete."],
            }
        )

        self.assertEqual(bible.structure_mode, NarrativeStructure.KISHOTENKETSU)
        self.assertEqual([act.key for act in bible.acts], ["ki", "sho", "ten", "ketsu"])
        self.assertEqual(bible.current_act, "ten")

        bible.set_structure_mode(NarrativeStructure.THREE_ACT)
        self.assertEqual(bible.structure_mode, NarrativeStructure.THREE_ACT)
        self.assertEqual([act.name for act in bible.acts], [
            "Setup",
            "Confrontation",
            "Resolution",
        ])
        self.assertEqual(bible.current_act, "setup")
        self.assertEqual(bible.premise, "A courier carries a forbidden map.")
        self.assertEqual(bible.characters, [{"name": "Sera"}])
        self.assertEqual(bible.memories, ["The map is incomplete."])

        loaded = StoryBible.from_json(bible.to_json())
        self.assertEqual(loaded.to_dict(), bible.to_dict())

    def test_every_act_requires_a_non_blank_goal(self) -> None:
        with self.assertRaises(ValueError):
            StoryBible.from_dict(
                {
                    "acts": [
                        {"key": "setup", "name": "Setup", "goal": "  "},
                    ]
                }
            )

    def test_prompt_prioritizes_hard_world_rules_and_preserves_player_freedom(self) -> None:
        bible = StoryBible(
            current_act="setup",
            world_rules=[
                {"text": "Magic cannot bring the dead back.", "hard_constraint": True},
            ],
        )

        prompt = build_story_bible_context(bible)

        self.assertIn("Magic cannot bring the dead back.", prompt)
        self.assertIn("override free improvisation", prompt.lower())
        self.assertIn("preserve player freedom", prompt.lower())


class FakeOllama:
    def __init__(self, reply: str = "The road forks beneath the storm.") -> None:
        self.reply = reply
        self.calls: list[dict] = []

    def chat(self, *, model: str, messages: list[dict[str, str]], options=None) -> str:
        self.calls.append({"model": model, "messages": messages, "options": options})
        return self.reply


class StoryBiblePromptIntegrationTests(unittest.TestCase):
    def test_chat_injects_current_act_goal_and_hook_guidance(self) -> None:
        fake = FakeOllama()
        client = TestClient(
            create_app(
                settings=Settings(ollama_model="test-model"),
                ollama_client=fake,
            )
        )
        bible = StoryBible(
            current_act="confrontation",
            premise="A courier is pursued by the Crown.",
        )

        response = client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "I hide in a barn."}],
                "story_bible": bible.to_dict(),
            },
        )

        self.assertEqual(response.status_code, 200, response.text)
        injected = fake.calls[0]["messages"][0]
        prompt = injected["content"]
        confrontation = next(act for act in bible.acts if act.key == "confrontation")
        self.assertIn(confrontation.goal, prompt)
        self.assertIn("in-world hooks", prompt.lower())
        self.assertIn("preserve player freedom", prompt.lower())
        self.assertEqual(fake.calls[0]["messages"][1]["content"], "I hide in a barn.")

    def test_generation_fills_bible_from_premise(self) -> None:
        reply = json.dumps(
            {
                "premise": "A clockmaker discovers the city repeats each night.",
                "structure_mode": "kishotenketsu",
                "acts": [
                    {"key": "ki", "name": "Ki", "goal": "Introduce the clockmaker."},
                    {"key": "sho", "name": "Sho", "goal": "Reveal the repeating night."},
                    {"key": "ten", "name": "Ten", "goal": "Expose who resets time."},
                    {"key": "ketsu", "name": "Ketsu", "goal": "Resolve the time loop."},
                ],
                "world_rules": [
                    {
                        "text": "The city's clock tower cannot be entered.",
                        "hard_constraint": True,
                    }
                ],
                "characters": [{"name": "Mara", "role": "clockmaker"}],
                "memories": ["Mara found a stopped pocket watch."],
            }
        )
        fake = FakeOllama(reply=reply)

        bible = generate_story_bible(
            premise="A clockmaker discovers the city repeats each night.",
            model="test-model",
            ollama_client=fake,
            structure_mode=NarrativeStructure.KISHOTENKETSU,
            characters=[{"name": "Eli", "role": "apprentice"}],
            memories=["The clock stopped at midnight."],
        )

        self.assertEqual(bible.structure_mode, NarrativeStructure.KISHOTENKETSU)
        self.assertEqual(len(bible.acts), 4)
        self.assertEqual(
            [character["name"] for character in bible.characters], ["Eli", "Mara"]
        )
        self.assertEqual(
            bible.memories,
            ["The clock stopped at midnight.", "Mara found a stopped pocket watch."],
        )
        self.assertIn("Eli", fake.calls[0]["messages"][1]["content"])
        self.assertIn("valid JSON", fake.calls[0]["messages"][0]["content"])

    def test_generate_endpoint_returns_a_story_bible(self) -> None:
        fake = FakeOllama(
            reply=json.dumps(
                {
                    "acts": [
                        {"key": "setup", "name": "Setup", "goal": "Introduce the hero."},
                        {
                            "key": "confrontation",
                            "name": "Confrontation",
                            "goal": "Escalate the conflict.",
                        },
                        {
                            "key": "resolution",
                            "name": "Resolution",
                            "goal": "Resolve the conflict.",
                        },
                    ]
                }
            )
        )
        client = TestClient(
            create_app(
                settings=Settings(ollama_model="test-model"),
                ollama_client=fake,
            )
        )

        response = client.post(
            "/api/story-bible/generate",
            json={"premise": "A gardener finds a door in the moon."},
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["premise"], "A gardener finds a door in the moon.")
        self.assertEqual(response.json()["structure_mode"], "three_act")


if __name__ == "__main__":
    unittest.main()
