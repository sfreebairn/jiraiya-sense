"""Tests for one-tap 'Surprise me' story creation (Issue #11).

Spec: docs/specs/08-surprise-me-story.md

Covers both versions:
- true no-prompts surprise (`#surprise-story-button`), and
- genre/concept surprise (`#surprise-concept-input` + `#surprise-concept-button`),
plus the universal narrator rule (the AI never thinks, speaks, or acts for
the user's insert character).

Stdlib unittest only. Each test uses its own tempfile.TemporaryDirectory()
database and a fake Ollama client, so no network calls are made and the real
`data/` folder is never touched.
"""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.ollama import OllamaConnectionError, OllamaError
from app.main import create_app
from app.storage import StoryStore

DEFAULT_MODEL = "default-model:latest"
SETTINGS_MODEL = "settings-model:latest"
REQUEST_MODEL = "request-model:latest"
FIRST_INSTALLED = "first-installed:latest"

STYLES = ("photorealistic", "anime", "digital-art", "oil-painting", "watercolor")

CONCEPT = "cyberpunk train heist"

STATIC_DIR = Path(__file__).resolve().parent.parent / "app" / "static"

HAPPY_REPLY: dict[str, Any] = {
    "title": "Lanterns Over Kestrel Bay",
    "setup_prompt": "You narrate a mystery in a foggy harbour town.",
    "story_memory": "The harbour master vanished on the night of the festival.",
    "visual_style": "watercolor",
    "characters": [
        {
            "name": "Old Bram",
            "notes": "Retired sailor who saw the lanterns go dark",
            "appearance": "Weathered face, yellow raincoat",
        },
        {
            "name": "Suki",
            "notes": "Harbour clerk hiding a ledger",
            "appearance": "Short black hair, round glasses",
        },
    ],
    "opening_message": (
        "Fog rolls over Kestrel Bay as the festival lanterns flicker out one by "
        "one. Old Bram waves from the pier, holding up a wet ledger."
    ),
}


class FakeOllamaClient:
    """Stand-in for OllamaClient that records chat calls and returns a canned reply."""

    def __init__(
        self,
        reply: str | None = None,
        models: list[str] | None = None,
    ) -> None:
        self.reply = json.dumps(HAPPY_REPLY) if reply is None else reply
        self.error: Exception | None = None
        self.models = [FIRST_INSTALLED, "second-installed:latest"] if models is None else models
        self.list_models_error: Exception | None = None
        self.chat_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.list_models_calls = 0

    def list_models(self) -> list[str]:
        self.list_models_calls += 1
        if self.list_models_error is not None:
            raise self.list_models_error
        return list(self.models)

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
        yield "The fog thickens."

    def prompt_text(self, calls: list[dict[str, Any]] | None = None) -> str:
        calls = self.chat_calls if calls is None else calls
        assert calls, "no Ollama call recorded"
        return "\n".join(str(m.get("content", "")) for m in calls[-1]["messages"])


VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
}


class _TreeParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = {"tag": "#root", "attrs": {}, "children": [], "parent": None, "text": ""}
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = {
            "tag": tag,
            "attrs": {k: (v if v is not None else "") for k, v in attrs},
            "children": [],
            "parent": self.stack[-1],
            "text": "",
        }
        self.stack[-1]["children"].append(node)
        if tag not in VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index]["tag"] == tag:
                del self.stack[index:]
                return

    def handle_data(self, data):
        self.stack[-1]["text"] += data


def parse_html(html: str) -> dict:
    parser = _TreeParser()
    parser.feed(html)
    parser.close()
    return parser.root


def walk(node: dict):
    for child in node["children"]:
        yield child
        yield from walk(child)


def find_by_id(root: dict, element_id: str) -> dict | None:
    for node in walk(root):
        if node["attrs"].get("id") == element_id:
            return node
    return None


def ancestors(node: dict):
    parent = node["parent"]
    while parent is not None:
        yield parent
        parent = parent["parent"]


def node_text(node: dict) -> str:
    return (node["text"] + "".join(node_text(c) for c in node["children"])).strip()


def document_order(root: dict) -> list[dict]:
    return list(walk(root))


def parse_css(css: str) -> list[tuple[str | None, str, dict[str, str]]]:
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    rules: list[tuple[str | None, str, dict[str, str]]] = []

    def parse_block(text: str, media: str | None) -> None:
        pos = 0
        while True:
            brace = text.find("{", pos)
            if brace == -1:
                return
            prelude = text[pos:brace].strip()
            depth = 1
            end = brace + 1
            while end < len(text) and depth:
                if text[end] == "{":
                    depth += 1
                elif text[end] == "}":
                    depth -= 1
                end += 1
            body = text[brace + 1 : end - 1]
            if prelude.startswith("@media"):
                parse_block(body, prelude)
            elif not prelude.startswith("@"):
                decls: dict[str, str] = {}
                for decl in body.split(";"):
                    if ":" in decl:
                        prop, value = decl.split(":", 1)
                        decls[prop.strip().lower()] = " ".join(value.split())
                for selector in prelude.split(","):
                    rules.append((media, " ".join(selector.split()), decls))
            pos = end

    parse_block(css, None)
    return rules


def rules_matching(rules, predicate) -> list[dict[str, str]]:
    return [decls for _media, sel, decls in rules if predicate(sel)]


def px(value: str | None) -> float | None:
    if not value:
        return None
    match = re.match(r"\s*([\d.]+)px", value)
    return float(match.group(1)) if match else None


class SurpriseTestCase(unittest.TestCase):
    settings_model = SETTINGS_MODEL

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "nested" / "jiraiya_sense.db"
        self.store = StoryStore(self.db_path)
        self.fake = FakeOllamaClient()
        self.make_client()

    def make_client(self, settings_model: str | None = None) -> None:
        settings = Settings(
            ollama_model=self.settings_model if settings_model is None else settings_model,
            db_path=str(self.db_path),
        )
        self.app = create_app(
            settings=settings, ollama_client=self.fake, story_store=self.store
        )
        self.client = TestClient(self.app)

    # -- helpers -----------------------------------------------------------

    def surprise(self, body: Any = ..., **kwargs: Any):
        if body is ...:
            return self.client.post("/api/stories/surprise", **kwargs)
        return self.client.post("/api/stories/surprise", json=body, **kwargs)

    def set_reply(self, data: Any) -> None:
        self.fake.reply = data if isinstance(data, str) else json.dumps(data)

    def reply_with(self, **changes: Any) -> dict[str, Any]:
        data = json.loads(json.dumps(HAPPY_REPLY))
        for key, value in changes.items():
            if value is ...:
                data.pop(key, None)
            else:
                data[key] = value
        return data

    def db_snapshot(self) -> tuple[int, int, int]:
        stories = self.store.list_stories()
        characters = sum(len(self.store.list_characters(s.id)) for s in stories)
        messages = sum(len(self.store.list_messages(s.id)) for s in stories)
        return len(stories), characters, messages

    def assert_failed_without_orphans(self, response, status: int) -> None:
        self.assertEqual(response.status_code, status, response.text)
        detail = response.json().get("detail")
        self.assertIsInstance(detail, str)
        self.assertTrue(detail.strip(), "error detail should be a clear message")
        self.assertEqual(self.db_snapshot(), (0, 0, 0), "no orphan story may be created")

    def opening_content(self, data: dict) -> str:
        opening = data["opening_message"]
        if isinstance(opening, dict):
            return opening["content"]
        return opening

    def html_tree(self) -> dict:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        return parse_html(response.text)

    def js(self) -> str:
        return self.client.get("/static/app.js").text

    def css_rules(self):
        return parse_css(self.client.get("/static/styles.css").text)


# ---------------------------------------------------------------------------
# Request body handling
# ---------------------------------------------------------------------------


class SurpriseRequestBodyTests(SurpriseTestCase):
    def test_omitted_body_creates_story(self) -> None:
        response = self.surprise()
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(len(self.fake.chat_calls), 1)

    def test_empty_json_object_creates_story(self) -> None:
        response = self.surprise({})
        self.assertEqual(response.status_code, 201, response.text)

    def test_null_fields_are_accepted(self) -> None:
        response = self.surprise(
            {"concept": None, "model": None, "visual_style": None, "options": None}
        )
        self.assertEqual(response.status_code, 201, response.text)

    def test_wrong_types_return_422_without_creating_story(self) -> None:
        response = self.surprise({"concept": ["not", "a", "string"]})
        self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.db_snapshot(), (0, 0, 0))
        self.assertEqual(self.fake.chat_calls, [])


# ---------------------------------------------------------------------------
# True surprise (no concept)
# ---------------------------------------------------------------------------


class TrueSurpriseTests(SurpriseTestCase):
    def test_creates_story_with_generated_fields(self) -> None:
        response = self.surprise({})
        self.assertEqual(response.status_code, 201, response.text)
        data = response.json()
        self.assertEqual(set(data) >= {"story", "characters", "opening_message"}, True)
        story = data["story"]
        self.assertEqual(story["title"], HAPPY_REPLY["title"])
        self.assertEqual(story["setup_prompt"], HAPPY_REPLY["setup_prompt"])
        self.assertEqual(story["story_memory"], HAPPY_REPLY["story_memory"])
        self.assertEqual(story["visual_style"], "watercolor")

    def test_story_is_persisted(self) -> None:
        data = self.surprise({}).json()
        stored = self.store.get_story(data["story"]["id"])
        self.assertEqual(stored.title, HAPPY_REPLY["title"])
        self.assertEqual(stored.story_memory, HAPPY_REPLY["story_memory"])
        self.assertEqual(stored.style, "watercolor")
        self.assertIn(stored.id, [s.id for s in self.store.list_stories()])

    def test_starting_characters_are_saved(self) -> None:
        data = self.surprise({}).json()
        names = [c["name"] for c in data["characters"]]
        self.assertEqual(names, ["Old Bram", "Suki"])
        self.assertEqual(data["characters"][0]["notes"], HAPPY_REPLY["characters"][0]["notes"])
        self.assertEqual(
            data["characters"][1]["appearance"], HAPPY_REPLY["characters"][1]["appearance"]
        )
        stored = self.store.list_characters(data["story"]["id"])
        self.assertEqual([c.name for c in stored], ["Old Bram", "Suki"])

    def test_opening_message_saved_as_first_assistant_message(self) -> None:
        data = self.surprise({}).json()
        self.assertEqual(self.opening_content(data), HAPPY_REPLY["opening_message"])
        messages = self.store.list_messages(data["story"]["id"])
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0].role, "assistant")
        self.assertEqual(messages[0].content, HAPPY_REPLY["opening_message"])

    def test_get_story_returns_opening_scene_and_cast(self) -> None:
        data = self.surprise({}).json()
        detail = self.client.get(f"/api/stories/{data['story']['id']}").json()
        self.assertEqual([m["content"] for m in detail["messages"]], [HAPPY_REPLY["opening_message"]])
        self.assertEqual(len(detail["characters"]), 2)

    def test_next_chat_turn_continues_from_opening_scene(self) -> None:
        data = self.surprise({}).json()
        story_id = data["story"]["id"]
        response = self.client.post(
            f"/api/stories/{story_id}/messages", json={"content": "I walk toward Bram."}
        )
        self.assertEqual(response.status_code, 201, response.text)
        sent = self.fake.chat_calls[-1]["messages"]
        self.assertIn(
            {"role": "assistant", "content": HAPPY_REPLY["opening_message"]}, sent
        )

    def test_true_surprise_prompt_asks_model_to_invent_everything(self) -> None:
        self.surprise({})
        prompt = self.fake.prompt_text().lower()
        for key in ("title", "setup_prompt", "story_memory", "visual_style", "characters", "opening_message"):
            with self.subTest(key=key):
                self.assertIn(key, prompt)
        for style in STYLES:
            with self.subTest(style=style):
                self.assertIn(style, prompt)
        self.assertNotIn(CONCEPT, prompt)
        self.assertRegex(prompt, r"invent|original|from scratch|surprise|your choice|any genre")

    def test_blank_concept_behaves_like_true_surprise(self) -> None:
        self.surprise({"concept": "   \n "})
        prompt = self.fake.prompt_text().lower()
        self.assertRegex(prompt, r"invent|original|from scratch|surprise|your choice|any genre")

    def test_requests_json_format(self) -> None:
        self.surprise({})
        self.assertEqual(self.fake.chat_calls[0]["format"], "json")

    def test_options_are_passed_to_chat(self) -> None:
        self.surprise({"options": {"temperature": 0.9}})
        self.assertEqual(self.fake.chat_calls[0]["options"], {"temperature": 0.9})

    def test_each_call_creates_a_separate_story(self) -> None:
        first = self.surprise({}).json()["story"]["id"]
        second = self.surprise({}).json()["story"]["id"]
        self.assertNotEqual(first, second)
        self.assertEqual(len(self.store.list_stories()), 2)


# ---------------------------------------------------------------------------
# Concept surprise
# ---------------------------------------------------------------------------


class ConceptSurpriseTests(SurpriseTestCase):
    def test_concept_is_included_in_prompt(self) -> None:
        response = self.surprise({"concept": CONCEPT})
        self.assertEqual(response.status_code, 201, response.text)
        self.assertIn(CONCEPT, self.fake.prompt_text())

    def test_concept_is_trimmed_before_going_into_prompt(self) -> None:
        self.surprise({"concept": "   cozy tavern fantasy  "})
        prompt = self.fake.prompt_text()
        self.assertIn("cozy tavern fantasy", prompt)
        self.assertNotIn("   cozy tavern fantasy", prompt)

    def test_concept_story_is_saved_with_cast_and_opening(self) -> None:
        data = self.surprise({"concept": CONCEPT}).json()
        story_id = data["story"]["id"]
        self.assertEqual(len(self.store.list_characters(story_id)), 2)
        messages = self.store.list_messages(story_id)
        self.assertEqual([(m.role, m.content) for m in messages], [("assistant", HAPPY_REPLY["opening_message"])])

    def test_concept_prompt_still_describes_json_shape_and_requests_json(self) -> None:
        self.surprise({"concept": CONCEPT})
        prompt = self.fake.prompt_text()
        for key in ("title", "setup_prompt", "story_memory", "visual_style", "characters", "opening_message"):
            with self.subTest(key=key):
                self.assertIn(key, prompt)
        self.assertEqual(self.fake.chat_calls[0]["format"], "json")

    def test_concept_with_model_and_style(self) -> None:
        data = self.surprise(
            {"concept": CONCEPT, "model": REQUEST_MODEL, "visual_style": "anime"}
        ).json()
        self.assertEqual(self.fake.chat_calls[0]["model"], REQUEST_MODEL)
        self.assertEqual(data["story"]["visual_style"], "anime")


# ---------------------------------------------------------------------------
# Model resolution
# ---------------------------------------------------------------------------


class SurpriseModelTests(SurpriseTestCase):
    def test_request_model_wins_over_settings(self) -> None:
        self.surprise({"model": REQUEST_MODEL})
        self.assertEqual(self.fake.chat_calls[0]["model"], REQUEST_MODEL)

    def test_settings_model_is_used_when_request_has_none(self) -> None:
        self.surprise({})
        self.assertEqual(self.fake.chat_calls[0]["model"], SETTINGS_MODEL)

    def test_blank_request_model_falls_back_to_settings(self) -> None:
        self.surprise({"model": "   "})
        self.assertEqual(self.fake.chat_calls[0]["model"], SETTINGS_MODEL)

    def test_first_installed_model_when_no_request_or_settings_model(self) -> None:
        self.make_client(settings_model="")
        response = self.surprise({})
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(self.fake.chat_calls[0]["model"], FIRST_INSTALLED)

    def test_no_model_anywhere_returns_400(self) -> None:
        self.make_client(settings_model="")
        self.fake.models = []
        response = self.surprise({})
        self.assert_failed_without_orphans(response, 400)
        self.assertEqual(self.fake.chat_calls, [])

    def test_list_models_connection_error_returns_503(self) -> None:
        self.make_client(settings_model="")
        self.fake.list_models_error = OllamaConnectionError("Could not connect to Ollama")
        response = self.surprise({})
        self.assert_failed_without_orphans(response, 503)

    def test_list_models_error_returns_502(self) -> None:
        self.make_client(settings_model="")
        self.fake.list_models_error = OllamaError("Ollama returned HTTP 500")
        response = self.surprise({})
        self.assert_failed_without_orphans(response, 502)

    def test_story_records_used_model(self) -> None:
        data = self.surprise({"model": REQUEST_MODEL}).json()
        self.assertEqual(self.store.get_story(data["story"]["id"]).model, REQUEST_MODEL)


# ---------------------------------------------------------------------------
# Visual style
# ---------------------------------------------------------------------------


class SurpriseVisualStyleTests(SurpriseTestCase):
    def test_request_style_overrides_model_style(self) -> None:
        data = self.surprise({"visual_style": "oil-painting"}).json()
        self.assertEqual(data["story"]["visual_style"], "oil-painting")

    def test_request_style_is_case_insensitive(self) -> None:
        data = self.surprise({"visual_style": " Anime "}).json()
        self.assertEqual(data["story"]["visual_style"], "anime")

    def test_model_style_used_when_request_has_none(self) -> None:
        self.set_reply(self.reply_with(visual_style="digital-art"))
        data = self.surprise({}).json()
        self.assertEqual(data["story"]["visual_style"], "digital-art")

    def test_unknown_model_style_falls_back_to_photorealistic(self) -> None:
        self.set_reply(self.reply_with(visual_style="claymation"))
        data = self.surprise({}).json()
        self.assertEqual(data["story"]["visual_style"], "photorealistic")

    def test_missing_model_style_falls_back_to_photorealistic(self) -> None:
        self.set_reply(self.reply_with(visual_style=...))
        data = self.surprise({}).json()
        self.assertEqual(data["story"]["visual_style"], "photorealistic")

    def test_unknown_request_style_is_ignored(self) -> None:
        data = self.surprise({"visual_style": "pixel-art"}).json()
        self.assertEqual(data["story"]["visual_style"], "watercolor")


# ---------------------------------------------------------------------------
# Characters and optional fields in the reply
# ---------------------------------------------------------------------------


class SurpriseCharacterTests(SurpriseTestCase):
    def test_blank_and_invalid_characters_are_skipped(self) -> None:
        self.set_reply(
            self.reply_with(
                characters=[
                    {"name": "  ", "notes": "blank"},
                    "not a dict",
                    {"notes": "no name"},
                    {"name": 42},
                    {"name": " Mira ", "notes": None, "appearance": "Tall"},
                ]
            )
        )
        data = self.surprise({}).json()
        self.assertEqual([c["name"] for c in data["characters"]], ["Mira"])
        self.assertEqual(data["characters"][0]["notes"], "")
        self.assertEqual(data["characters"][0]["appearance"], "Tall")

    def test_missing_characters_gives_empty_list(self) -> None:
        self.set_reply(self.reply_with(characters=...))
        response = self.surprise({})
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["characters"], [])

    def test_characters_not_a_list_gives_empty_list(self) -> None:
        self.set_reply(self.reply_with(characters="Old Bram and Suki"))
        response = self.surprise({})
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["characters"], [])

    def test_missing_setup_and_memory_become_empty_strings(self) -> None:
        self.set_reply(self.reply_with(setup_prompt=..., story_memory=...))
        response = self.surprise({})
        self.assertEqual(response.status_code, 201, response.text)
        story = response.json()["story"]
        self.assertEqual(story["setup_prompt"], "")
        self.assertEqual(story["story_memory"], "")

    def test_generated_fields_are_trimmed(self) -> None:
        self.set_reply(
            self.reply_with(
                title="  Trimmed Title \n",
                opening_message="\n  The scene opens.  ",
            )
        )
        data = self.surprise({}).json()
        self.assertEqual(data["story"]["title"], "Trimmed Title")
        messages = self.store.list_messages(data["story"]["id"])
        self.assertEqual(messages[0].content, "The scene opens.")


# ---------------------------------------------------------------------------
# Parsing tolerant replies and errors
# ---------------------------------------------------------------------------


class SurpriseParsingTests(SurpriseTestCase):
    def test_markdown_fenced_json_reply(self) -> None:
        self.set_reply("\x60\x60\x60json\n" + json.dumps(HAPPY_REPLY) + "\n\x60\x60\x60")
        response = self.surprise({})
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["story"]["title"], HAPPY_REPLY["title"])

    def test_json_embedded_in_prose(self) -> None:
        self.set_reply("Here is your story:\n" + json.dumps(HAPPY_REPLY) + "\nEnjoy!")
        response = self.surprise({})
        self.assertEqual(response.status_code, 201, response.text)


class SurpriseErrorTests(SurpriseTestCase):
    def test_invalid_json_returns_502_without_orphan(self) -> None:
        self.set_reply("{not json")
        self.assert_failed_without_orphans(self.surprise({}), 502)

    def test_plain_prose_returns_502_without_orphan(self) -> None:
        self.set_reply("Once upon a time there was a bay.")
        self.assert_failed_without_orphans(self.surprise({}), 502)

    def test_json_array_returns_502_without_orphan(self) -> None:
        self.set_reply(json.dumps([HAPPY_REPLY]))
        self.assert_failed_without_orphans(self.surprise({}), 502)

    def test_empty_reply_returns_502_without_orphan(self) -> None:
        self.set_reply("")
        self.assert_failed_without_orphans(self.surprise({}), 502)

    def test_missing_title_returns_502_without_orphan(self) -> None:
        self.set_reply(self.reply_with(title=...))
        self.assert_failed_without_orphans(self.surprise({}), 502)

    def test_blank_title_returns_502_without_orphan(self) -> None:
        self.set_reply(self.reply_with(title="   "))
        self.assert_failed_without_orphans(self.surprise({}), 502)

    def test_non_string_title_returns_502_without_orphan(self) -> None:
        self.set_reply(self.reply_with(title=17))
        self.assert_failed_without_orphans(self.surprise({}), 502)

    def test_missing_opening_message_returns_502_without_orphan(self) -> None:
        self.set_reply(self.reply_with(opening_message=...))
        self.assert_failed_without_orphans(self.surprise({}), 502)

    def test_blank_opening_message_returns_502_without_orphan(self) -> None:
        self.set_reply(self.reply_with(opening_message=" \n "))
        self.assert_failed_without_orphans(self.surprise({}), 502)

    def test_concept_mode_invalid_reply_returns_502_without_orphan(self) -> None:
        self.set_reply(self.reply_with(opening_message=...))
        self.assert_failed_without_orphans(self.surprise({"concept": CONCEPT}), 502)

    def test_ollama_error_returns_502_without_orphan(self) -> None:
        self.fake.error = OllamaError("Ollama returned HTTP 500: CUDA error")
        response = self.surprise({})
        self.assert_failed_without_orphans(response, 502)
        self.assertIn("CUDA error", response.json()["detail"])

    def test_ollama_connection_error_returns_503_without_orphan(self) -> None:
        self.fake.error = OllamaConnectionError("Could not connect to Ollama")
        self.assert_failed_without_orphans(self.surprise({}), 503)

    def test_failure_keeps_existing_stories_untouched(self) -> None:
        existing = self.store.create_story("Existing story")
        self.store.append_message(existing.id, "user", "Hello")
        before = self.db_snapshot()
        self.set_reply("garbage")
        response = self.surprise({})
        self.assertEqual(response.status_code, 502, response.text)
        self.assertEqual(self.db_snapshot(), before)


# ---------------------------------------------------------------------------
# Universal narrator rule
# ---------------------------------------------------------------------------

# The rule must say the model never thinks, speaks, or acts for the user's
# character. Checks are substring/keyword based so wording can vary.
def assert_narrator_rule(test: unittest.TestCase, text: str) -> None:
    lowered = text.lower()
    test.assertRegex(lowered, r"\bnever\b|do not|don't|must not", "rule should forbid something")
    for verb in ("think", "speak", "act"):
        test.assertIn(verb, lowered, f"narrator rule should mention '{verb}'")
    test.assertRegex(
        lowered,
        r"user|player|insert",
        "narrator rule should refer to the user's / player's character",
    )


class NarratorRuleChatTests(SurpriseTestCase):
    def manual_story(self, **fields: Any):
        return self.store.create_story("Manual story", **fields)

    def test_non_streaming_chat_includes_rule_for_manual_story(self) -> None:
        story = self.manual_story(setup_prompt="A quiet village.")
        response = self.client.post(
            f"/api/stories/{story.id}/messages", json={"content": "I look around."}
        )
        self.assertEqual(response.status_code, 201, response.text)
        messages = self.fake.chat_calls[-1]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        assert_narrator_rule(self, messages[0]["content"])

    def test_streaming_chat_includes_rule_for_manual_story(self) -> None:
        story = self.manual_story(setup_prompt="A quiet village.")
        response = self.client.post(
            f"/api/stories/{story.id}/messages/stream", json={"content": "I look around."}
        )
        self.assertEqual(response.status_code, 200, response.text)
        messages = self.fake.stream_calls[-1]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        assert_narrator_rule(self, messages[0]["content"])

    def test_rule_present_even_when_story_has_no_setup_or_style(self) -> None:
        story = self.store.create_story("Bare", style="")
        self.client.post(f"/api/stories/{story.id}/messages", json={"content": "Hi"})
        system = [m for m in self.fake.chat_calls[-1]["messages"] if m["role"] == "system"]
        self.assertEqual(len(system), 1, "expected a system message with the narrator rule")
        assert_narrator_rule(self, system[0]["content"])

    def test_streaming_rule_present_even_when_story_has_no_setup_or_style(self) -> None:
        story = self.store.create_story("Bare", style="")
        self.client.post(f"/api/stories/{story.id}/messages/stream", json={"content": "Hi"})
        system = [m for m in self.fake.stream_calls[-1]["messages"] if m["role"] == "system"]
        self.assertEqual(len(system), 1, "expected a system message with the narrator rule")
        assert_narrator_rule(self, system[0]["content"])

    def test_rule_keeps_existing_sections(self) -> None:
        story = self.manual_story(setup_prompt="Setup text.", story_memory="It rains.")
        self.store.add_character(story.id, "Mara", appearance="Red cloak")
        self.client.post(f"/api/stories/{story.id}/messages", json={"content": "Hi"})
        content = self.fake.chat_calls[-1]["messages"][0]["content"]
        for piece in ("Setup text.", "Story memory:\nIt rains.", "- Mara: Red cloak", "Visual style: photorealistic"):
            with self.subTest(piece=piece):
                self.assertIn(piece, content)
        self.assertLess(content.index("Setup text."), content.index("Visual style: photorealistic"))

    def test_rule_applies_to_surprise_created_story_chat(self) -> None:
        data = self.surprise({}).json()
        self.client.post(
            f"/api/stories/{data['story']['id']}/messages", json={"content": "I wave back."}
        )
        assert_narrator_rule(self, self.fake.chat_calls[-1]["messages"][0]["content"])


class NarratorRuleSurprisePromptTests(SurpriseTestCase):
    def test_true_surprise_prompt_includes_rule(self) -> None:
        self.surprise({})
        assert_narrator_rule(self, self.fake.prompt_text())

    def test_concept_surprise_prompt_includes_rule(self) -> None:
        self.surprise({"concept": CONCEPT})
        prompt = self.fake.prompt_text()
        assert_narrator_rule(self, prompt)
        self.assertIn(CONCEPT, prompt)


# ---------------------------------------------------------------------------
# UI: true surprise button
# ---------------------------------------------------------------------------


class SurpriseButtonHtmlTests(SurpriseTestCase):
    def test_surprise_button_exists_in_stories_header(self) -> None:
        tree = self.html_tree()
        button = find_by_id(tree, "surprise-story-button")
        self.assertIsNotNone(button, "missing #surprise-story-button")
        self.assertEqual(button["tag"], "button")
        self.assertEqual(button["attrs"].get("type"), "button")
        self.assertIn("Surprise me", node_text(button))
        heading = find_by_id(tree, "new-story-button")
        self.assertIsNotNone(heading)
        parents = [a for a in ancestors(button)]
        new_story_parents = [a for a in ancestors(heading)]
        shared = [p for p in parents if p in new_story_parents and p["tag"] != "#root"]
        self.assertTrue(
            any("sidebar-heading" in p["attrs"].get("class", "") or p["tag"] == "aside" for p in shared),
            "Surprise me should live in the Stories header area",
        )
        sidebar = [a for a in parents if a["tag"] == "aside"]
        self.assertTrue(sidebar, "Surprise me should be inside the Stories sidebar")

    def test_surprise_button_has_button_styling(self) -> None:
        button = find_by_id(self.html_tree(), "surprise-story-button")
        self.assertIsNotNone(button)
        classes = button["attrs"].get("class", "").split()
        self.assertIn("button", classes)
        self.assertNotIn("button-danger", classes)

    def test_new_story_button_still_present(self) -> None:
        self.assertIsNotNone(find_by_id(self.html_tree(), "new-story-button"))


class SurpriseConceptHtmlTests(SurpriseTestCase):
    def test_concept_block_is_inside_new_story_form(self) -> None:
        tree = self.html_tree()
        field = find_by_id(tree, "surprise-concept-input")
        button = find_by_id(tree, "surprise-concept-button")
        self.assertIsNotNone(field, "missing #surprise-concept-input")
        self.assertIsNotNone(button, "missing #surprise-concept-button")
        form = find_by_id(tree, "new-story-form")
        self.assertIn(form, list(ancestors(field)))
        self.assertIn(form, list(ancestors(button)))

    def test_concept_block_comes_before_manual_title_field(self) -> None:
        order = document_order(self.html_tree())
        ids = [n["attrs"].get("id") for n in order]
        self.assertLess(ids.index("surprise-concept-input"), ids.index("story-title-input"))
        self.assertLess(ids.index("surprise-concept-button"), ids.index("story-title-input"))

    def test_concept_block_has_heading_text(self) -> None:
        tree = self.html_tree()
        form = find_by_id(tree, "new-story-form")
        text = node_text(form).lower()
        self.assertIn("genre or concept", text)

    def test_concept_button_is_type_button_and_labelled(self) -> None:
        button = find_by_id(self.html_tree(), "surprise-concept-button")
        self.assertIsNotNone(button)
        self.assertEqual(button["attrs"].get("type"), "button")
        self.assertIn("button", button["attrs"].get("class", "").split())
        self.assertTrue(node_text(button), "concept button needs a visible label")

    def test_concept_input_is_optional_text_with_examples_placeholder(self) -> None:
        field = find_by_id(self.html_tree(), "surprise-concept-input")
        self.assertIsNotNone(field)
        self.assertEqual(field["tag"], "input")
        self.assertNotIn("required", field["attrs"])
        self.assertNotEqual(field["attrs"].get("name"), "title")
        placeholder = field["attrs"].get("placeholder", "").lower()
        self.assertTrue(placeholder, "concept input needs a placeholder with examples")
        self.assertRegex(placeholder, r"heist|fantasy|mystery|noir|cyberpunk|e\.g\.")

    def test_concept_input_has_label(self) -> None:
        tree = self.html_tree()
        labels = [n for n in walk(tree) if n["tag"] == "label"]
        self.assertTrue(
            any(l["attrs"].get("for") == "surprise-concept-input" for l in labels),
            "concept input should have an associated <label>",
        )


class SurpriseJsTests(SurpriseTestCase):
    def test_js_references_all_surprise_elements(self) -> None:
        js = self.js()
        for element_id in ("surprise-story-button", "surprise-concept-input", "surprise-concept-button"):
            with self.subTest(element_id=element_id):
                self.assertIn(element_id, js)

    def test_js_posts_to_surprise_endpoint(self) -> None:
        self.assertIn("/api/stories/surprise", self.js())

    def test_js_sends_concept(self) -> None:
        self.assertRegex(self.js(), r"\bconcept\b")

    def test_js_passes_preferred_model(self) -> None:
        js = self.js()
        index = js.find("/api/stories/surprise")
        self.assertNotEqual(index, -1)
        self.assertIn("preferredModel", js)

    def test_js_shows_progress_text_while_generating(self) -> None:
        self.assertRegex(self.js(), r"Dreaming|Creating")

    def test_js_disables_surprise_buttons_and_restores_in_finally(self) -> None:
        js = self.js()
        self.assertIn("surprise-story-button", js)
        self.assertIn("surprise-concept-button", js)
        self.assertIn("disabled", js)
        self.assertIn("finally", js)

    def test_js_opens_generated_story(self) -> None:
        js = self.js()
        self.assertIn("/api/stories/surprise", js)
        self.assertIn("openStory", js)
        self.assertIn("refreshStories", js)

    def test_js_clears_concept_input(self) -> None:
        js = self.js()
        self.assertRegex(js, r"surprise-concept-input|surpriseConceptInput")

    def test_js_has_no_inner_html(self) -> None:
        self.assertNotIn("innerHTML", self.js())


class SurpriseCssTests(SurpriseTestCase):
    def test_buttons_keep_44px_touch_target(self) -> None:
        rules = self.css_rules()
        base = [d for d in rules_matching(rules, lambda s: s == ".button")]
        self.assertTrue(base)
        heights = [px(d.get("min-height")) for d in base if "min-height" in d]
        self.assertTrue(heights and max(h for h in heights if h is not None) >= 44)
        for selector_part in ("surprise-story-button", "surprise-concept-button", "surprise-button"):
            for decls in rules_matching(rules, lambda s, p=selector_part: p in s):
                for prop in ("min-height", "height"):
                    value = px(decls.get(prop))
                    if value is not None:
                        self.assertGreaterEqual(value, 44, f"{selector_part} {prop} too small")

    def test_css_styles_surprise_button(self) -> None:
        rules = self.css_rules()
        matches = rules_matching(
            rules, lambda s: "surprise-story-button" in s or "surprise-button" in s
        )
        self.assertTrue(matches, "expected CSS for the Surprise me button")

    def test_css_styles_concept_block(self) -> None:
        rules = self.css_rules()
        matches = rules_matching(rules, lambda s: "surprise-concept" in s)
        self.assertTrue(matches, "expected CSS for the concept block")

    def test_stories_header_actions_can_wrap(self) -> None:
        rules = self.css_rules()
        wraps = rules_matching(
            rules,
            lambda s: "sidebar-heading" in s or "sidebar-actions" in s,
        )
        self.assertTrue(
            any("wrap" in d.get("flex-wrap", "") or "wrap" in d.get("flex-flow", "") for d in wraps),
            "Stories header should wrap on narrow screens",
        )


class SurpriseRegressionTests(SurpriseTestCase):
    def test_manual_story_creation_still_works(self) -> None:
        response = self.client.post("/api/stories", json={"title": "Manual"})
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(self.fake.chat_calls, [])

    def test_existing_ui_hooks_still_present(self) -> None:
        tree = self.html_tree()
        for element_id in (
            "new-story-button",
            "new-story-form",
            "story-title-input",
            "visual-style-select",
            "error-banner",
            "story-list",
        ):
            with self.subTest(element_id=element_id):
                self.assertIsNotNone(find_by_id(tree, element_id))


if __name__ == "__main__":
    unittest.main()
