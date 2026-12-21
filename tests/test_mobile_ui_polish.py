"""Tests for mobile UI polish: keyboard focus, starting characters,
single-model picker, clearer character labels, pinned Memory & Cast.

Spec: docs/specs/07-mobile-ui-polish.md

Stdlib unittest only. Each test uses its own tempfile.TemporaryDirectory()
database and a fake Ollama client, so no network calls are made and the real
``data/`` folder is never touched.
"""

from __future__ import annotations

import re
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.storage import StoryStore

DEFAULT_MODEL = "default-model:latest"

STATIC_DIR = Path(__file__).resolve().parent.parent / "app" / "static"

VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
}


class FakeOllamaClient:
    """Stand-in for OllamaClient that records chat and chat_stream calls."""

    def __init__(self, reply: str = "The tavern door creaks open.") -> None:
        self.reply = reply
        self.chat_calls: list[dict[str, Any]] = []

    def list_models(self) -> list[str]:
        return [DEFAULT_MODEL]

    def chat(self, model, messages, options=None) -> str:
        self.chat_calls.append(
            {"model": model, "messages": [dict(m) for m in messages], "options": options}
        )
        return self.reply

    def chat_stream(self, model, messages, options=None):
        self.chat_calls.append(
            {"model": model, "messages": [dict(m) for m in messages], "options": options}
        )
        yield self.reply


class _TreeParser(HTMLParser):
    """Tiny DOM tree: each node is {tag, attrs, children, parent}."""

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
        if tag not in VOID_TAGS:
            self.handle_endtag(tag)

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


def descendants_with_tag(node: dict, tag: str) -> list[dict]:
    return [n for n in walk(node) if n["tag"] == tag]


# ---------------------------------------------------------------------------
# Minimal CSS parsing (good enough for this hand-written stylesheet)
# ---------------------------------------------------------------------------


def parse_css(css: str) -> list[tuple[str | None, str, dict[str, str]]]:
    """Return [(media_query_or_None, selector, {prop: value})]."""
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


def declarations_for(rules, selector: str) -> dict[str, str]:
    """Merged base (non-media) declarations of rules whose selector is selector."""
    merged: dict[str, str] = {}
    for media, sel, decls in rules:
        if media is None and sel == selector:
            merged.update(decls)
    return merged


def declarations_for_any(rules, selectors: tuple[str, ...]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for selector in selectors:
        merged.update(declarations_for(rules, selector))
    return merged


def is_no_shrink(decls: dict[str, str]) -> bool:
    flex = decls.get("flex", "")
    return decls.get("flex-shrink") == "0" or bool(re.match(r"0\s+0\b", flex))


class MobilePolishTestCase(unittest.TestCase):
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

    def html(self) -> str:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        return response.text

    def dom(self) -> dict:
        return parse_html(self.html())

    def js(self) -> str:
        return self.client.get("/static/app.js").text

    def css(self) -> str:
        return self.client.get("/static/styles.css").text

    def css_rules(self):
        return parse_css(self.css())

    def characters(self, story_id: int) -> list[dict]:
        response = self.client.get(f"/api/stories/{story_id}/characters")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["characters"]


# ---------------------------------------------------------------------------
# Requirement 2 (backend): starting characters on POST /api/stories
# ---------------------------------------------------------------------------


class StartingCharactersApiTests(MobilePolishTestCase):
    def test_create_without_characters_keeps_story_only_response(self) -> None:
        response = self.client.post("/api/stories", json={"title": "Tavern"})
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(set(response.json()), {"story"})
        self.assertEqual(self.characters(response.json()["story"]["id"]), [])

    def test_create_with_empty_characters_list(self) -> None:
        response = self.client.post(
            "/api/stories", json={"title": "Tavern", "characters": []}
        )
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(self.characters(response.json()["story"]["id"]), [])

    def test_create_with_null_characters(self) -> None:
        response = self.client.post(
            "/api/stories", json={"title": "Tavern", "characters": None}
        )
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(self.characters(response.json()["story"]["id"]), [])

    def test_starting_characters_are_saved_in_order(self) -> None:
        response = self.client.post(
            "/api/stories",
            json={
                "title": "Raven's Hollow",
                "characters": [
                    {
                        "name": "Eldric",
                        "notes": "Innkeeper, wary of strangers",
                        "appearance": "Grey beard, leather apron",
                    },
                    {"name": "Mara", "notes": "Scout"},
                ],
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        data = response.json()
        self.assertEqual(set(data), {"story"})
        story_id = data["story"]["id"]

        chars = self.characters(story_id)
        self.assertEqual([c["name"] for c in chars], ["Eldric", "Mara"])
        self.assertEqual(chars[0]["notes"], "Innkeeper, wary of strangers")
        self.assertEqual(chars[0]["appearance"], "Grey beard, leather apron")
        self.assertEqual(chars[1]["notes"], "Scout")
        self.assertEqual(chars[1]["appearance"], "")
        for character in chars:
            self.assertEqual(character["story_id"], story_id)
            self.assertIsNone(character["reference_image_path"])

        stored = self.store.list_characters(story_id)
        self.assertEqual([c.name for c in stored], ["Eldric", "Mara"])

    def test_starting_characters_appear_in_get_story(self) -> None:
        response = self.client.post(
            "/api/stories",
            json={"title": "Tavern", "characters": [{"name": "Eldric"}]},
        )
        self.assertEqual(response.status_code, 201, response.text)
        story_id = response.json()["story"]["id"]
        detail = self.client.get(f"/api/stories/{story_id}")
        self.assertEqual(detail.status_code, 200, detail.text)
        self.assertEqual(
            [c["name"] for c in detail.json()["characters"]], ["Eldric"]
        )

    def test_starting_character_fields_are_trimmed(self) -> None:
        response = self.client.post(
            "/api/stories",
            json={
                "title": "Tavern",
                "characters": [
                    {
                        "name": "  Eldric \n",
                        "notes": "  Innkeeper  ",
                        "appearance": "\tGrey beard ",
                    }
                ],
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        chars = self.characters(response.json()["story"]["id"])
        self.assertEqual(len(chars), 1)
        self.assertEqual(chars[0]["name"], "Eldric")
        self.assertEqual(chars[0]["notes"], "Innkeeper")
        self.assertEqual(chars[0]["appearance"], "Grey beard")

    def test_null_notes_and_appearance_become_empty(self) -> None:
        response = self.client.post(
            "/api/stories",
            json={
                "title": "Tavern",
                "characters": [{"name": "Ghost", "notes": None, "appearance": None}],
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        chars = self.characters(response.json()["story"]["id"])
        self.assertEqual(len(chars), 1)
        self.assertEqual(chars[0]["notes"], "")
        self.assertEqual(chars[0]["appearance"], "")

    def test_blank_name_rows_are_skipped(self) -> None:
        response = self.client.post(
            "/api/stories",
            json={
                "title": "Tavern",
                "characters": [
                    {"name": "", "notes": "ignored"},
                    {"name": "Eldric"},
                    {"name": "   \t", "appearance": "ignored"},
                    {"name": "Mara"},
                ],
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        chars = self.characters(response.json()["story"]["id"])
        self.assertEqual([c["name"] for c in chars], ["Eldric", "Mara"])

    def test_blank_title_with_characters_returns_400_and_creates_nothing(self) -> None:
        response = self.client.post(
            "/api/stories",
            json={"title": "   ", "characters": [{"name": "Eldric"}]},
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(self.store.list_stories(), [])

    def test_malformed_characters_return_422_without_creating_story(self) -> None:
        bad_values = (
            "Eldric",
            {"name": "Eldric"},
            ["Eldric"],
            [{"notes": "no name"}],
            [{"name": 5}],
            [{"name": "Eldric", "notes": 5}],
            [{"name": "Eldric", "appearance": ["x"]}],
        )
        for value in bad_values:
            with self.subTest(characters=value):
                response = self.client.post(
                    "/api/stories", json={"title": "Tavern", "characters": value}
                )
                self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.store.list_stories(), [])

    def test_starting_characters_are_scoped_to_their_story(self) -> None:
        first = self.client.post(
            "/api/stories",
            json={"title": "One", "characters": [{"name": "Eldric"}]},
        ).json()["story"]
        second = self.client.post("/api/stories", json={"title": "Two"}).json()["story"]
        self.assertEqual([c["name"] for c in self.characters(first["id"])], ["Eldric"])
        self.assertEqual(self.characters(second["id"]), [])

    def test_starting_characters_feed_chat_system_prompt(self) -> None:
        response = self.client.post(
            "/api/stories",
            json={
                "title": "Tavern",
                "characters": [
                    {"name": "Eldric", "notes": "Innkeeper", "appearance": "Grey beard"}
                ],
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        story_id = response.json()["story"]["id"]
        reply = self.client.post(
            f"/api/stories/{story_id}/messages", json={"content": "Hello"}
        )
        self.assertEqual(reply.status_code, 201, reply.text)
        self.assertTrue(self.fake.chat_calls)
        sent = self.fake.chat_calls[-1]["messages"]
        system_text = "\n".join(m["content"] for m in sent if m["role"] == "system")
        self.assertIn("Eldric", system_text)
        self.assertIn("Grey beard", system_text)
        self.assertIn("Innkeeper", system_text)

    def test_other_story_fields_still_saved_with_characters(self) -> None:
        response = self.client.post(
            "/api/stories",
            json={
                "title": "Raven's Hollow",
                "setup_prompt": "A stormy night.",
                "visual_style": "anime",
                "model": "story-model:latest",
                "characters": [{"name": "Eldric"}],
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        story = response.json()["story"]
        self.assertEqual(story["setup_prompt"], "A stormy night.")
        self.assertEqual(story["visual_style"], "anime")
        self.assertEqual(story["model"], "story-model:latest")
        self.assertEqual([c["name"] for c in self.characters(story["id"])], ["Eldric"])


# ---------------------------------------------------------------------------
# Requirement 1: hide the Model picker when only one model is installed
# ---------------------------------------------------------------------------


class SingleModelPickerHtmlTests(MobilePolishTestCase):
    def test_model_selector_group_wraps_model_select(self) -> None:
        dom = self.dom()
        group = find_by_id(dom, "model-selector-group")
        self.assertIsNotNone(group, 'missing id="model-selector-group"')
        select = find_by_id(dom, "model-select")
        self.assertIsNotNone(select)
        self.assertIn(group, list(ancestors(select)))
        form = find_by_id(dom, "new-story-form")
        self.assertIn(form, list(ancestors(group)))
        labels = [
            label
            for label in descendants_with_tag(group, "label")
            if label["attrs"].get("for") == "model-select"
        ]
        self.assertTrue(labels, "Model label should be inside #model-selector-group")

    def test_model_selector_group_visible_by_default(self) -> None:
        group = find_by_id(self.dom(), "model-selector-group")
        self.assertIsNotNone(group, 'missing id="model-selector-group"')
        self.assertNotIn("hidden", group["attrs"])


class SingleModelPickerJsTests(MobilePolishTestCase):
    def test_js_references_model_selector_group(self) -> None:
        self.assertIn("model-selector-group", self.js())

    def test_js_hides_group_for_one_or_zero_models_and_shows_for_two_or_more(self) -> None:
        js = self.js()
        self.assertRegex(
            js,
            r"modelSelectorGroup\.hidden\s*=",
            "loadModels should toggle modelSelectorGroup.hidden",
        )
        self.assertRegex(
            js,
            r"models\.length\s*(?:<=\s*1|<\s*2|>=\s*2|>\s*1)",
            "visibility should depend on whether 2+ models are installed",
        )

    def test_js_still_autoselects_preferred_model(self) -> None:
        js = self.js()
        load_models = js.split("async function loadModels()", 1)[1]
        load_models = load_models.split("async function createStory(", 1)[0]
        self.assertRegex(
            load_models, r"elements\.modelSelect\.value\s*=\s*state\.preferredModel"
        )
        self.assertIn("state.preferredModel = data.models[0]", load_models)


# ---------------------------------------------------------------------------
# Requirement 2 (frontend): starting characters in the New Story form
# ---------------------------------------------------------------------------


class StartingCharactersUiTests(MobilePolishTestCase):
    def test_new_story_form_has_starting_characters_section(self) -> None:
        dom = self.dom()
        form = find_by_id(dom, "new-story-form")
        section = find_by_id(dom, "initial-characters-section")
        self.assertIsNotNone(section, 'missing id="initial-characters-section"')
        self.assertIn(form, list(ancestors(section)))
        self.assertIn("Starting characters (optional)", node_text(section))

        listing = find_by_id(dom, "initial-characters-list")
        self.assertIsNotNone(listing, 'missing id="initial-characters-list"')
        self.assertIn(section, list(ancestors(listing)))
        self.assertEqual(listing["children"], [], "character rows start empty")

        button = find_by_id(dom, "add-initial-character-button")
        self.assertIsNotNone(button, 'missing id="add-initial-character-button"')
        self.assertEqual(button["tag"], "button")
        self.assertEqual(button["attrs"].get("type"), "button")
        self.assertIn(section, list(ancestors(button)))
        self.assertIn("Add character", node_text(button))

    def test_starting_characters_section_is_before_form_actions(self) -> None:
        html = self.html()
        form_start = html.find('id="new-story-form"')
        section = html.find('id="initial-characters-section"')
        submit = html.find("Create story", form_start)
        self.assertNotEqual(section, -1)
        self.assertGreater(section, form_start)
        self.assertLess(section, submit)

    def test_js_builds_initial_character_rows(self) -> None:
        js = self.js()
        self.assertIn("add-initial-character-button", js)
        self.assertIn("initial-characters-list", js)
        for marker in (
            "initial-character-row",
            "initial-character-name",
            "initial-character-notes",
            "initial-character-appearance",
            "initial-character-remove",
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, js)
        self.assertIn("Remove", js)
        self.assertNotIn("innerHTML", js)

    def test_js_sends_characters_when_creating_story(self) -> None:
        js = self.js()
        create_story = js.split("async function createStory(", 1)[1]
        create_story = create_story.split("async function deleteStory(", 1)[0]
        self.assertIn("initial-character-row", js)
        self.assertRegex(create_story, r"\bcharacters\b")
        # Trimming may happen in a helper that createStory calls.
        self.assertRegex(js, r"\.trim\(\)")

    def test_js_resets_initial_character_rows(self) -> None:
        js = self.js()
        self.assertRegex(
            js,
            r"(?:initialCharactersList|initial-characters-list)[\s\S]{0,200}?"
            r"(?:replaceChildren\(\)|remove\(\))",
            "rows should be cleared from #initial-characters-list",
        )

    def test_css_styles_initial_characters(self) -> None:
        self.assertIn("initial-character", self.css())


# ---------------------------------------------------------------------------
# Requirement 3: clearer character field labels
# ---------------------------------------------------------------------------


class CharacterLabelTests(MobilePolishTestCase):
    def label_for(self, dom: dict, input_id: str) -> dict | None:
        for node in walk(dom):
            if node["tag"] == "label" and node["attrs"].get("for") == input_id:
                return node
        return None

    def test_memory_cast_notes_label_is_personality_and_role(self) -> None:
        label = self.label_for(self.dom(), "character-description-input")
        self.assertIsNotNone(label)
        self.assertEqual(node_text(label), "Personality & role")

    def test_memory_cast_appearance_label_is_for_photos(self) -> None:
        label = self.label_for(self.dom(), "character-appearance-input")
        self.assertIsNotNone(label)
        self.assertEqual(node_text(label), "Appearance (for photos)")

    def test_memory_cast_fields_have_placeholders(self) -> None:
        dom = self.dom()
        for input_id in ("character-description-input", "character-appearance-input"):
            with self.subTest(input_id=input_id):
                node = find_by_id(dom, input_id)
                self.assertIsNotNone(node)
                self.assertTrue(node["attrs"].get("placeholder", "").strip())

    def test_memory_cast_field_names_unchanged(self) -> None:
        dom = self.dom()
        self.assertEqual(
            find_by_id(dom, "character-description-input")["attrs"].get("name"), "notes"
        )
        self.assertEqual(
            find_by_id(dom, "character-appearance-input")["attrs"].get("name"),
            "appearance",
        )

    def test_old_description_label_is_gone(self) -> None:
        self.assertNotRegex(
            self.html(),
            r'<label[^>]*for="character-description-input"\s*>\s*Description\s*<',
        )

    def test_js_initial_rows_use_new_labels_and_placeholders(self) -> None:
        js = self.js()
        self.assertIn("Personality & role", js)
        self.assertIn("Appearance (for photos)", js)
        self.assertIn("placeholder", js)


# ---------------------------------------------------------------------------
# Requirement 4: mobile keyboard focus fix
# ---------------------------------------------------------------------------


class KeyboardFocusTests(MobilePolishTestCase):
    def test_viewport_meta_resizes_content(self) -> None:
        metas = [
            n
            for n in walk(self.dom())
            if n["tag"] == "meta" and n["attrs"].get("name") == "viewport"
        ]
        self.assertEqual(len(metas), 1)
        content = metas[0]["attrs"].get("content", "")
        self.assertIn("width=device-width", content)
        self.assertIn("viewport-fit=cover", content)
        self.assertIn("interactive-widget=resizes-content", content)

    def test_css_defines_app_height_variable(self) -> None:
        css = self.css()
        self.assertRegex(css, r"--app-height\s*:")
        self.assertRegex(css, r"var\(\s*--app-height")

    def test_js_tracks_visual_viewport(self) -> None:
        js = self.js()
        self.assertIn("visualViewport", js)
        self.assertRegex(js, r"visualViewport\.addEventListener\(\s*[\"']resize[\"']")
        self.assertRegex(js, r"visualViewport\.addEventListener\(\s*[\"']scroll[\"']")
        self.assertRegex(js, r"setProperty\(\s*[\"']--app-height[\"']")

    def test_js_scrolls_composer_into_view_on_message_focus(self) -> None:
        js = self.js()
        match = re.search(
            r"messageInput\.addEventListener\(\s*[\"']focus[\"']", js
        )
        self.assertIsNotNone(match, "#message-input needs a focus listener")
        # The focus handler may call a helper, so accept scrollIntoView anywhere
        # in app.js as long as the focus listener exists.
        self.assertIn("scrollIntoView", js)


# ---------------------------------------------------------------------------
# Requirement 5: pinned chat header and Memory & Cast access
# ---------------------------------------------------------------------------


class PinnedHeaderCssTests(MobilePolishTestCase):
    def test_shell_is_locked_to_viewport_height(self) -> None:
        rules = self.css_rules()
        shell = declarations_for(rules, ".app-shell")
        height = shell.get("height", "")
        self.assertTrue(
            "--app-height" in height or "dvh" in height,
            f".app-shell needs a fixed viewport height, got {height!r}",
        )
        page = declarations_for_any(
            rules, ("html, body", "html", "body", ".app-shell")
        )
        self.assertEqual(page.get("overflow"), "hidden", "page itself must not scroll")

    def test_flex_chain_can_shrink(self) -> None:
        rules = self.css_rules()
        for selector in (".app-layout", ".chat-panel", ".chat-view"):
            with self.subTest(selector=selector):
                decls = declarations_for(rules, selector)
                self.assertEqual(decls.get("min-height"), "0")

    def test_only_transcript_scrolls(self) -> None:
        transcript = declarations_for(self.css_rules(), ".chat-transcript")
        self.assertEqual(transcript.get("min-height"), "0")
        self.assertEqual(transcript.get("overflow-y"), "auto")
        flex = transcript.get("flex", "") + " " + transcript.get("flex-grow", "")
        self.assertRegex(flex, r"1")

    def test_chat_heading_is_pinned(self) -> None:
        heading = declarations_for(self.css_rules(), ".chat-heading")
        sticky = heading.get("position") == "sticky" and heading.get("top") == "0"
        self.assertTrue(
            sticky or is_no_shrink(heading),
            ".chat-heading must stay pinned at the top",
        )

    def test_memory_button_lives_in_chat_heading(self) -> None:
        button = find_by_id(self.dom(), "story-details-button")
        self.assertIsNotNone(button)
        classes = [a["attrs"].get("class", "").split() for a in ancestors(button)]
        self.assertTrue(any("chat-heading" in c for c in classes))

    def test_details_panel_sits_under_heading_and_scrolls_itself(self) -> None:
        html = self.html()
        heading = html.find('class="chat-heading"')
        panel = html.find('id="story-details-panel"')
        transcript = html.find('id="chat-transcript"')
        composer = html.find('id="composer-form"')
        self.assertLess(heading, panel)
        self.assertLess(panel, transcript)
        self.assertLess(transcript, composer)

        panel_css = declarations_for(self.css_rules(), ".story-details-panel")
        self.assertIn("max-height", panel_css)
        self.assertEqual(panel_css.get("overflow-y"), "auto")
        self.assertTrue(
            is_no_shrink(panel_css), ".story-details-panel should not shrink away"
        )

    def test_composer_stays_at_bottom(self) -> None:
        composer = declarations_for(self.css_rules(), ".composer")
        self.assertTrue(is_no_shrink(composer), ".composer should not shrink")


# ---------------------------------------------------------------------------
# Requirement 5 (follow-up): hide on scroll down, reveal on scroll up
# ---------------------------------------------------------------------------


class ScrollRevealHeaderCssTests(MobilePolishTestCase):
    def media_declarations(self, selector: str, media_fragment: str) -> dict[str, str]:
        merged: dict[str, str] = {}
        for media, sel, decls in self.css_rules():
            if media is not None and media_fragment in media and sel == selector:
                merged.update(decls)
        return merged

    def test_app_height_supports_dvh(self) -> None:
        css = self.css()
        self.assertRegex(css, r"--app-height\s*:\s*100vh")
        self.assertRegex(
            css,
            r"@supports\s*\(\s*height\s*:\s*100dvh\s*\)\s*\{\s*:root\s*\{[^}]*--app-height\s*:\s*100dvh",
        )

    def test_shell_has_no_conflicting_min_height(self) -> None:
        shell = declarations_for(self.css_rules(), ".app-shell")
        self.assertEqual(shell.get("height"), "var(--app-height)")
        self.assertEqual(shell.get("max-height"), "var(--app-height)")
        self.assertNotIn("min-height", shell)
        self.assertEqual(shell.get("overflow"), "hidden")

    def test_flex_chain_clips_overflow(self) -> None:
        rules = self.css_rules()
        for selector in (".app-layout", ".chat-panel", ".chat-view"):
            with self.subTest(selector=selector):
                self.assertEqual(declarations_for(rules, selector).get("overflow"), "hidden")

    def test_desktop_media_keeps_min_height_zero(self) -> None:
        for selector in (".chat-panel", ".chat-view"):
            with self.subTest(selector=selector):
                decls = self.media_declarations(selector, "min-width: 800px")
                self.assertNotEqual(
                    decls.get("min-height"),
                    "calc(100vh - 72px)",
                    f"{selector} must not override min-height: 0 on desktop",
                )
                if "min-height" in decls:
                    self.assertEqual(decls["min-height"], "0")
        self.assertNotIn("calc(100vh - 72px)", self.css())

    def test_chat_heading_is_sticky_and_animatable(self) -> None:
        heading = declarations_for(self.css_rules(), ".chat-heading")
        self.assertEqual(heading.get("position"), "sticky")
        self.assertEqual(heading.get("top"), "0")
        self.assertIn("z-index", heading)
        self.assertIn("max-height", heading)
        self.assertEqual(heading.get("overflow"), "hidden")
        self.assertIn("max-height", heading.get("transition", ""))

    def test_chat_heading_hidden_rule_collapses(self) -> None:
        hidden = declarations_for(self.css_rules(), ".chat-heading.is-hidden")
        self.assertTrue(hidden, ".chat-heading.is-hidden rule is missing")
        self.assertEqual(hidden.get("max-height"), "0")
        self.assertEqual(hidden.get("min-height"), "0")
        self.assertEqual(hidden.get("opacity"), "0")
        self.assertEqual(hidden.get("pointer-events"), "none")


class ScrollRevealHeaderJsTests(MobilePolishTestCase):
    def scroll_handler(self) -> str:
        js = self.js()
        match = re.search(
            r"elements\.transcript\.addEventListener\(\s*['\"]scroll['\"]",
            js,
        )
        self.assertIsNotNone(match, "app.js must listen to scroll on elements.transcript")
        return js[match.start() : match.start() + 900]

    def test_js_references_chat_heading(self) -> None:
        self.assertRegex(
            self.js(),
            r"chatHeading\s*:\s*document\.querySelector\(\s*['\"]\.chat-heading['\"]",
        )

    def test_js_listens_to_transcript_scroll_passively(self) -> None:
        handler = self.scroll_handler()
        self.assertRegex(handler, r"passive\s*:\s*true")
        self.assertIn("lastTranscriptScrollTop", self.js())

    def test_js_toggles_is_hidden_by_scroll_direction(self) -> None:
        handler = self.scroll_handler()
        self.assertIn("is-hidden", self.js())
        self.assertRegex(self.js(), r"classList\.toggle\(\s*['\"]is-hidden['\"]")
        self.assertRegex(handler, r"delta\s*>\s*\d+", "scroll down should hide")
        self.assertRegex(handler, r"delta\s*<\s*-\d+", "scroll up should reveal")
        self.assertIn("setChatHeadingHidden(true)", handler)
        self.assertIn("setChatHeadingHidden(false)", handler)

    def test_js_keeps_header_visible_when_details_panel_open(self) -> None:
        js = self.js()
        setter = re.search(r"function setChatHeadingHidden\([^)]*\)\s*\{", js)
        self.assertIsNotNone(setter, "setChatHeadingHidden helper is missing")
        body = js[setter.end() : setter.end() + 400]
        self.assertIn("elements.storyDetailsPanel.hidden", body)
        self.assertIn("elements.storyDetailsPanel.hidden", self.scroll_handler())

    def test_js_reveals_header_on_details_button_click(self) -> None:
        js = self.js()
        clicks = [
            m.start()
            for m in re.finditer(
                r"elements\.storyDetailsButton\.addEventListener\(\s*['\"]click['\"]",
                js,
            )
        ]
        self.assertTrue(clicks)
        self.assertTrue(
            any(
                "revealChatHeading" in js[start : start + 1200]
                or "setChatHeadingHidden(false)" in js[start : start + 1200]
                for start in clicks
            ),
            "clicking Memory & Cast should reveal the header",
        )

    def test_js_reveals_header_when_opening_story(self) -> None:
        js = self.js()
        start = js.index("async function openStory(")
        body = js[start : js.index("async function", start + 10)]
        self.assertTrue(
            "revealChatHeading()" in body or "setChatHeadingHidden(false)" in body,
            "opening a story should show the header",
        )

    def test_js_has_no_inner_html(self) -> None:
        self.assertNotIn("innerHTML", self.js())


# ---------------------------------------------------------------------------
# Requirement 5 (follow-up 2): also hide the top banner and Stories strip
# ---------------------------------------------------------------------------


class MobileTopChromeCssTests(MobilePolishTestCase):
    def mobile_declarations(self, selector: str) -> dict[str, str]:
        merged: dict[str, str] = {}
        for media, sel, decls in self.css_rules():
            if media is not None and "max-width: 799px" in media and sel == selector:
                merged.update(decls)
        return merged

    def test_mobile_topbar_and_sidebar_are_animatable(self) -> None:
        for selector in (".topbar", ".story-sidebar"):
            with self.subTest(selector=selector):
                decls = self.mobile_declarations(selector)
                transition = decls.get("transition", "")
                for prop in ("max-height", "padding", "opacity", "border-color"):
                    self.assertIn(prop, transition, f"{selector} should animate {prop}")
                finite = decls.get("max-height") or declarations_for(
                    self.css_rules(), selector
                ).get("max-height")
                self.assertTrue(
                    finite and finite not in ("none", "0"),
                    f"{selector} needs a finite max-height so it can animate",
                )

    def test_mobile_sidebar_keeps_own_scrolling_while_visible(self) -> None:
        decls = self.mobile_declarations(".story-sidebar")
        self.assertNotEqual(
            decls.get("overflow"), "hidden",
            "visible Stories strip / New Story form should still scroll on phones",
        )

    def test_chrome_hidden_collapses_topbar_and_sidebar_on_mobile(self) -> None:
        for selector in (
            ".app-shell.chrome-hidden .topbar",
            ".app-shell.chrome-hidden .story-sidebar",
        ):
            with self.subTest(selector=selector):
                decls = self.mobile_declarations(selector)
                self.assertTrue(decls, f"{selector} rule missing in max-width: 799px")
                self.assertEqual(decls.get("max-height"), "0")
                self.assertEqual(decls.get("min-height"), "0")
                self.assertEqual(decls.get("padding-top"), "0")
                self.assertEqual(decls.get("padding-bottom"), "0")
                self.assertEqual(decls.get("border-bottom-width"), "0")
                self.assertEqual(decls.get("opacity"), "0")
                self.assertEqual(decls.get("overflow"), "hidden")
                self.assertEqual(decls.get("pointer-events"), "none")

    def test_chrome_hidden_only_applies_on_mobile(self) -> None:
        rules = [sel for _m, sel, _d in self.css_rules() if "chrome-hidden" in sel]
        self.assertTrue(rules, "no .chrome-hidden rules found")
        for media, sel, _decls in self.css_rules():
            if "chrome-hidden" in sel:
                with self.subTest(selector=sel, media=media):
                    self.assertIsNotNone(media, "chrome-hidden rules must be mobile-only")
                    self.assertIn("max-width: 799px", media)

    def test_desktop_sidebar_untouched_by_chrome_hidden(self) -> None:
        for media, sel, decls in self.css_rules():
            if media is not None and "min-width: 800px" in media:
                self.assertNotIn("chrome-hidden", sel)
                if sel == ".story-sidebar":
                    self.assertNotEqual(decls.get("max-height"), "0")


class MobileTopChromeJsTests(MobilePolishTestCase):
    def setter_body(self) -> str:
        js = self.js()
        setter = re.search(r"function setChatHeadingHidden\([^)]*\)\s*\{", js)
        self.assertIsNotNone(setter, "setChatHeadingHidden helper is missing")
        return js[setter.end() : setter.end() + 800]

    def test_js_references_app_shell(self) -> None:
        self.assertRegex(
            self.js(),
            r"appShell\s*:\s*document\.querySelector\(\s*['\"]\.app-shell['\"]",
        )

    def test_js_toggles_chrome_hidden_on_app_shell(self) -> None:
        body = self.setter_body()
        self.assertRegex(
            body,
            r"elements\.appShell\.classList\.toggle\(\s*['\"]chrome-hidden['\"]",
        )
        self.assertRegex(body, r"classList\.toggle\(\s*['\"]is-hidden['\"]")

    def test_js_keeps_chrome_visible_when_details_or_new_story_open(self) -> None:
        body = self.setter_body()
        self.assertIn("elements.storyDetailsPanel.hidden", body)
        self.assertIn("elements.newStoryForm.hidden", body)
        self.assertRegex(body, r"shouldHide\s*=\s*false")

    def test_js_reveals_chrome_when_opening_new_story_form(self) -> None:
        js = self.js()
        start = js.index("elements.newStoryButton.addEventListener(")
        body = js[start : start + 700]
        self.assertIn("!elements.newStoryForm.hidden", body)
        self.assertTrue(
            "setChatHeadingHidden(false)" in body or "revealChatHeading()" in body,
            "opening New story should show the top chrome",
        )


# ---------------------------------------------------------------------------
# Regression guards
# ---------------------------------------------------------------------------


class RegressionGuardTests(MobilePolishTestCase):
    def test_existing_hooks_still_present(self) -> None:
        html = self.html()
        for element_id in (
            "story-list",
            "new-story-form",
            "model-select",
            "chat-view",
            "story-details-button",
            "story-details-panel",
            "character-form",
            "auto-memory-button",
            "chat-transcript",
            "composer-form",
            "message-input",
        ):
            with self.subTest(element_id=element_id):
                self.assertIn(f'id="{element_id}"', html)

    def test_ui_files_have_no_external_urls(self) -> None:
        for name in ("index.html", "styles.css", "app.js"):
            text = (STATIC_DIR / name).read_text(encoding="utf-8").lower()
            for marker in ("http://", "https://", "//cdn.", "jsdelivr", "unpkg.com"):
                with self.subTest(file=name, marker=marker):
                    self.assertNotIn(marker, text)


if __name__ == "__main__":
    unittest.main()
