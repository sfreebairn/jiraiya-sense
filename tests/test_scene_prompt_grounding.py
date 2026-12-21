"""TDD tests for spec 11: scene prompt grounding.

Spec: docs/specs/11-scene-prompt-grounding.md

- fallback / Ollama request use only cast members present in the scene
- non-cast background people are described from Story Memory / recent context
- fallback keeps word budget for the scene (cap appearances)
- parser accepts more usable Ollama replies; fallbacks are logged

Stdlib unittest only; Ollama and ComfyUI are faked.
"""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from app import prompts
from tests.test_local_image_generation import ImageApiTestCase

FENCE = chr(96) * 3

KIKI_LOOK = (
    "5'9\", small waist, J-cup bust, wears thigh-high socks, a skirt above the knee, "
    "a white blouse (now torn), and black, almost purple hair down to her hips. "
    "She has double eyelids, a narrow nose, porcelain skin, and red lips and cheeks."
)
ORSIMER_LOOK = (
    "white American male. 6'6\" 300 lbs of muscle, bald, grey beard. "
    "In the city he works as a bodyguard."
)
TRAIN_SCENE = (
    'Man 3, a burly figure with a thick beard, speaks up over the din, "Alright boys." '
    "He grabs Kiki roughly, trying to bend her over the train seat.\n\n"
    "Kiki looks out at the crowd of men, her gaze landing on a large, imposing foreign "
    'man who has been watching. She cries out, "Help!"\n\n'
    "The foreigner holds Kiki protectively to his chest, glaring down the group of men.\n\n"
    "The man guides her to an empty seat near the window. He sits beside her as the "
    "train speeds on through the night."
)
MEDIUM_SCENE = (
    "Kiki sits beside the foreign man on an empty seat near the window of the train car "
    "as the train speeds on through the night."
)


def story(style="photorealistic", memory="", setup=""):
    return SimpleNamespace(style=style, story_memory=memory, setup_prompt=setup)


def character(name, appearance):
    return SimpleNamespace(name=name, appearance=appearance, notes="")


def message(content, role="assistant"):
    return SimpleNamespace(content=content, role=role)


KIKI = character("Kiki", KIKI_LOOK)
ORSIMER = character("Orsimer", ORSIMER_LOOK)


def fallback(scene, characters, recent=(), story_obj=None):
    target = message(scene)
    kwargs = {}
    if recent:
        kwargs["recent_messages"] = list(recent)
    try:
        return prompts.finalize_scene_prompt(
            scene, story_obj or story(), characters, target, from_model=False, **kwargs
        )
    except TypeError:
        # recent_messages keyword not implemented yet: fall back to the old signature
        return prompts.finalize_scene_prompt(
            scene, story_obj or story(), characters, target, from_model=False
        )


# --------------------------------------------------------------------------
# Fix 1: only cast members present in the scene
# --------------------------------------------------------------------------


class SceneCastSelectionTests(unittest.TestCase):
    def test_absent_cast_member_left_out_of_fallback(self):
        prompt = fallback(TRAIN_SCENE, [KIKI, ORSIMER]).lower()
        self.assertIn("kiki", prompt)
        self.assertNotIn("orsimer", prompt)
        self.assertNotIn("in the city", prompt)
        self.assertNotIn("bodyguard", prompt)

    def test_absent_cast_member_left_out_of_ollama_request(self):
        target = message(TRAIN_SCENE)
        user = prompts.build_scene_image_prompt_messages(
            story(), [KIKI, ORSIMER], [target], target
        )[1]["content"]
        self.assertIn("porcelain skin", user)
        self.assertNotIn("Orsimer", user)
        self.assertNotIn("bodyguard", user)

    def test_absent_cast_member_does_not_raise_headcount(self):
        count = prompts.scene_person_count("Kiki sits by the window.", "", [KIKI, ORSIMER])
        self.assertEqual(count, 1)
        prompt = fallback("Kiki sits by the window.", [KIKI, ORSIMER]).lower()
        self.assertNotIn("two people", prompt)
        self.assertNotIn("orsimer", prompt)

    def test_both_named_cast_members_kept(self):
        mira = character("Mira", "red hair, green cloak")
        bram = character("Old Bram", "weathered face, yellow raincoat")
        prompt = fallback("Old Bram and Mira stand on the pier.", [bram, mira]).lower()
        self.assertIn("yellow raincoat", prompt)
        self.assertIn("green cloak", prompt)

    def test_single_cast_member_kept_when_not_named(self):
        bram = character("Old Bram", "weathered face, yellow raincoat")
        prompt = fallback("A lantern swings above the ledger.", [bram]).lower()
        self.assertIn("yellow raincoat", prompt)

    def test_no_cast_named_uses_recent_messages(self):
        recent = [message("Kiki boards the train.", "user"), message("She sits down.")]
        prompt = fallback("She sits down by the window.", [KIKI, ORSIMER], recent=recent).lower()
        self.assertIn("kiki", prompt)
        self.assertNotIn("orsimer", prompt)


class ApiSceneCastTests(ImageApiTestCase):
    def test_api_fallback_excludes_absent_cast_member(self):
        self.store.add_character(self.story.id, "Mira", appearance="red hair, green cloak")
        self.ollama.reply = "Sorry, I cannot help with that."
        data = self.generate().json()
        prompt = data["positive_prompt"].lower()
        self.assertIn("yellow raincoat", prompt)
        self.assertNotIn("green cloak", prompt)
        self.assertNotIn("mira", prompt)


# --------------------------------------------------------------------------
# Non-cast / background people
# --------------------------------------------------------------------------


class BackgroundPeopleContextTests(ImageApiTestCase):
    def test_builder_instructs_background_people_from_memory_and_context(self):
        target = message(TRAIN_SCENE)
        system = prompts.build_scene_image_prompt_messages(
            story(memory="The men on the train wear dark suits."),
            [KIKI, ORSIMER],
            [target],
            target,
        )[0]["content"].lower()
        self.assertRegex(system, r"not in the cast|non-cast|background|bystander")
        self.assertIn("story memory", system)
        self.assertRegex(system, r"recent (story )?context|recent messages")

    def test_api_sends_memory_setup_and_earlier_messages(self):
        self.store.append_message(
            self.story.id, "assistant", "Men in dark wool coats crowd the harbour office."
        )
        target = self.store.append_message(
            self.story.id, "assistant", "Old Bram faces the men in dark wool coats."
        )
        response = self.client.post(f"/api/stories/{self.story.id}/messages/{target.id}/image")
        self.assertEqual(response.status_code, 200, response.text)
        text = self.ollama.prompt_text()
        self.assertIn("The harbour master vanished.", text)  # story memory
        self.assertIn("A foggy harbour town.", text)  # setup prompt
        self.assertIn("Men in dark wool coats crowd the harbour office.", text)
        self.assertIn("Old Bram faces the men in dark wool coats.", text)


# --------------------------------------------------------------------------
# Fix 2: fallback keeps room for the scene
# --------------------------------------------------------------------------


class FallbackSceneBudgetTests(unittest.TestCase):
    def test_long_scene_keeps_scene_words(self):
        prompt = fallback(TRAIN_SCENE, [KIKI, ORSIMER])
        self.assertLessEqual(len(prompt.split()), prompts.MAX_SCENE_PROMPT_WORDS)
        self.assertIn("train", prompt.lower(), prompt)
        self.assertNotIn("orsimer", prompt.lower())

    def test_two_long_appearances_do_not_crowd_out_scene(self):
        man = character("Foreign Man", ORSIMER_LOOK + " He wears a long grey coat and heavy boots.")
        prompt = fallback(MEDIUM_SCENE, [KIKI, man]).lower()
        self.assertLessEqual(len(prompt.split()), prompts.MAX_SCENE_PROMPT_WORDS)
        for word in ("train", "window", "night"):
            self.assertIn(word, prompt, prompt)
        self.assertTrue(prompt.startswith("photorealistic"), prompt)

    def test_appearance_snippet_is_capped(self):
        prompt = fallback(MEDIUM_SCENE, [KIKI])
        lowered = prompt.lower()
        # The tail of Kiki's 41-word appearance must not survive a 15-word cap.
        self.assertNotIn("red lips and cheeks", lowered, prompt)
        self.assertIn("train", lowered)

    def test_short_scene_still_has_appearance_before_scene(self):
        bram = character("Old Bram", "weathered face, yellow raincoat")
        prompt = fallback("Old Bram waves from the pier, holding a wet ledger.", [bram]).lower()
        self.assertLess(prompt.index("yellow raincoat"), prompt.index("wet ledger"))


# --------------------------------------------------------------------------
# Fix 3: parser accepts more usable replies
# --------------------------------------------------------------------------


class ParserAcceptsUsableRepliesTests(unittest.TestCase):
    def positive(self, text):
        parsed = prompts.parse_image_prompt_response(text)
        self.assertIsInstance(parsed, dict, repr(text))
        value = parsed.get("positive_prompt")
        self.assertIsInstance(value, str, repr(parsed))
        self.assertTrue(value.strip())
        return value

    def test_alias_key_prompt(self):
        self.assertIn("sailor", self.positive('{"prompt": "watercolor, sailor, pier"}'))

    def test_alias_key_description(self):
        self.assertIn("sailor", self.positive('{"description": "watercolor, sailor, pier"}'))

    def test_list_valued_positive_prompt(self):
        value = self.positive('{"positive_prompt": ["watercolor", "sailor", "pier"]}')
        for tag in ("watercolor", "sailor", "pier"):
            self.assertIn(tag, value)

    def test_markdown_bold_labels(self):
        parsed = prompts.parse_image_prompt_response(
            "**Positive Prompt:** watercolor, sailor, pier\n**Negative Prompt:** blurry"
        )
        self.assertIsInstance(parsed, dict)
        self.assertEqual(parsed.get("positive_prompt"), "watercolor, sailor, pier")
        self.assertEqual(parsed.get("negative_prompt"), "blurry")

    def test_intro_line_dropped(self):
        value = self.positive("Here is the prompt:\nA woman, red hair, pier, dusk, wide shot")
        self.assertFalse(value.lower().startswith("here is"), value)
        self.assertIn("red hair", value)

    def test_truncated_json_recovered(self):
        value = self.positive('{"positive_prompt": "watercolor, sailor on the pier, dusk')
        self.assertIn("sailor on the pier", value)

    def test_plain_visual_prose_accepted(self):
        value = self.positive("A weathered sailor in a yellow raincoat waves from the pier.")
        self.assertIn("yellow raincoat", value)

    def test_still_rejects_refusals_and_junk(self):
        for text in ("Sorry, I cannot help with that.", "", "[1, 2]", "I'm unable to create that image."):
            self.assertIsNone(prompts.parse_image_prompt_response(text), repr(text))

    def test_existing_formats_still_work(self):
        reply = {"positive_prompt": "a, b, c", "negative_prompt": "d"}
        self.assertEqual(prompts.parse_image_prompt_response(json.dumps(reply)), reply)
        fenced = FENCE + "json\n" + json.dumps(reply) + "\n" + FENCE
        self.assertEqual(prompts.parse_image_prompt_response(fenced), reply)


class ApiParserAndLoggingTests(ImageApiTestCase):
    def test_alias_key_reply_used_not_fallback(self):
        self.ollama.reply = json.dumps({"prompt": "watercolor, weathered sailor, wet ledger, pier"})
        data = self.generate().json()
        self.assertIn("weathered sailor", data["positive_prompt"])

    def test_fallback_is_logged_with_preview(self):
        self.ollama.reply = "Sorry, I cannot help with that."
        with self.assertLogs("app.routes.images", level="WARNING") as logs:
            self.assertEqual(self.generate().status_code, 200)
        joined = "\n".join(logs.output).lower()
        self.assertIn("fallback", joined)
        self.assertIn("sorry, i cannot help", joined)

    def test_no_fallback_warning_when_model_prompt_used(self):
        with self.assertNoLogs("app.routes.images", level="WARNING"):
            self.assertEqual(self.generate().status_code, 200)


if __name__ == "__main__":
    unittest.main()
