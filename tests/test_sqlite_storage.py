"""Tests for SQLite story, character, and message storage.

Spec: docs/specs/02-sqlite-storage.md

Stdlib unittest only. Each test uses its own tempfile.TemporaryDirectory().
``app.storage.sqlite`` is imported inside helpers so that, before the storage
package exists, each new test fails on its own while the baseline tests still
run and pass.
"""

from __future__ import annotations

import dataclasses
import importlib
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import ModuleType


def load_storage() -> ModuleType:
    """Import the storage module under test (implemented in Issue #2)."""
    return importlib.import_module("app.storage.sqlite")


class StorageTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "jiraiya.db"
        self.storage = load_storage()
        self.store = self.storage.StoryStore(self.db_path)

    def reopen(self):
        """Open a new StoryStore on the same database file (simulates a restart)."""
        return self.storage.StoryStore(self.db_path)

    def rows(self, sql: str, params: tuple = ()) -> list[tuple]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            return conn.execute(sql, params).fetchall()

    def execute(self, sql: str, params: tuple = ()) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute(sql, params)


class DatabaseSetupTests(StorageTestCase):
    def test_creates_database_in_nested_missing_directory(self) -> None:
        db_path = self.tmp / "nested" / "deeper" / "data" / "jiraiya.db"
        self.assertFalse(db_path.parent.exists())

        store = self.storage.StoryStore(db_path)
        story = store.create_story("Nested")

        self.assertTrue(db_path.is_file())
        self.assertEqual(store.get_story(story.id).title, "Nested")

    def test_accepts_string_path(self) -> None:
        store = self.storage.StoryStore(str(self.tmp / "string-path.db"))
        self.assertEqual(store.list_stories(), [])

    def test_creates_expected_tables(self) -> None:
        names = {row[0] for row in self.rows("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertTrue({"stories", "characters", "messages"} <= names)

    def test_data_persists_across_store_instances(self) -> None:
        story = self.store.create_story("Persisted", setup_prompt="A quiet inn.")
        self.store.add_character(story.id, "Mara", appearance="Red hair")
        self.store.append_message(story.id, "user", "Hello")

        reopened = self.reopen()

        self.assertEqual(reopened.get_story(story.id).setup_prompt, "A quiet inn.")
        self.assertEqual([c.name for c in reopened.list_characters(story.id)], ["Mara"])
        self.assertEqual([m.content for m in reopened.list_messages(story.id)], ["Hello"])

    def test_reopening_existing_database_keeps_data(self) -> None:
        self.store.create_story("First")
        self.reopen()
        self.reopen()
        self.assertEqual(len(self.store.list_stories()), 1)


class ExceptionTests(StorageTestCase):
    def test_not_found_errors_are_lookup_errors(self) -> None:
        for name in ("StoryNotFoundError", "CharacterNotFoundError", "MessageNotFoundError"):
            with self.subTest(name=name):
                self.assertTrue(issubclass(getattr(self.storage, name), LookupError))


class StoryTests(StorageTestCase):
    def test_create_story_returns_story_with_defaults(self) -> None:
        story = self.store.create_story("The Tavern")

        self.assertIsInstance(story, self.storage.Story)
        self.assertIsInstance(story.id, int)
        self.assertEqual(story.title, "The Tavern")
        self.assertEqual(story.setup_prompt, "")
        self.assertEqual(story.story_memory, "")
        self.assertEqual(story.style, "photorealistic")
        self.assertEqual(story.model, "")
        self.assertTrue(story.created_at)
        self.assertEqual(story.created_at, story.updated_at)

    def test_create_story_stores_all_fields(self) -> None:
        story = self.store.create_story(
            "Quest",
            setup_prompt="You arrive at dusk.",
            story_memory="The king is missing.",
            style="anime",
            model="stheno",
        )
        loaded = self.store.get_story(story.id)
        self.assertEqual(loaded, story)
        self.assertEqual(loaded.setup_prompt, "You arrive at dusk.")
        self.assertEqual(loaded.story_memory, "The king is missing.")
        self.assertEqual(loaded.style, "anime")
        self.assertEqual(loaded.model, "stheno")

    def test_story_is_frozen_dataclass(self) -> None:
        story = self.store.create_story("Frozen")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            story.title = "Changed"  # type: ignore[misc]

    def test_create_story_rejects_blank_title(self) -> None:
        for title in ("", "   ", "\n\t"):
            with self.subTest(title=title):
                with self.assertRaises(ValueError):
                    self.store.create_story(title)
        self.assertEqual(self.store.list_stories(), [])

    def test_get_story_missing_raises(self) -> None:
        with self.assertRaises(self.storage.StoryNotFoundError):
            self.store.get_story(999)

    def test_list_stories_empty(self) -> None:
        self.assertEqual(self.store.list_stories(), [])

    def test_list_stories_newest_updated_first(self) -> None:
        a = self.store.create_story("A")
        b = self.store.create_story("B")
        c = self.store.create_story("C")
        # Pin distinct timestamps so ordering does not depend on clock resolution.
        for story, stamp in ((a, "2026-01-01"), (b, "2026-01-02"), (c, "2026-01-03")):
            self.execute(
                "UPDATE stories SET updated_at = ? WHERE id = ?",
                (stamp + "T00:00:00.000000+00:00", story.id),
            )
        self.assertEqual([s.id for s in self.store.list_stories()], [c.id, b.id, a.id])

        self.store.update_story(a.id, story_memory="Updated")
        self.assertEqual([s.id for s in self.store.list_stories()], [a.id, c.id, b.id])

        self.store.append_message(b.id, "user", "Hi")
        self.assertEqual([s.id for s in self.store.list_stories()], [b.id, a.id, c.id])

    def test_update_story_changes_only_given_fields(self) -> None:
        story = self.store.create_story("Old", setup_prompt="setup", style="anime")

        updated = self.store.update_story(story.id, title="New", story_memory="memory")

        self.assertEqual(updated.title, "New")
        self.assertEqual(updated.story_memory, "memory")
        self.assertEqual(updated.setup_prompt, "setup")
        self.assertEqual(updated.style, "anime")
        self.assertEqual(self.store.get_story(story.id), updated)

    def test_update_story_can_change_style_model_and_setup(self) -> None:
        story = self.store.create_story("S")
        updated = self.store.update_story(
            story.id, setup_prompt="new setup", style="oil painting", model="m1"
        )
        self.assertEqual(updated.setup_prompt, "new setup")
        self.assertEqual(updated.style, "oil painting")
        self.assertEqual(updated.model, "m1")

    def test_update_story_bumps_updated_at(self) -> None:
        story = self.store.create_story("S")
        self.execute(
            "UPDATE stories SET updated_at = ? WHERE id = ?",
            ("2000-01-01T00:00:00.000000+00:00", story.id),
        )
        updated = self.store.update_story(story.id, title="S2")
        self.assertGreater(updated.updated_at, "2000-01-01T00:00:00.000000+00:00")
        self.assertEqual(updated.created_at, story.created_at)

    def test_update_story_rejects_blank_title(self) -> None:
        story = self.store.create_story("Keep")
        with self.assertRaises(ValueError):
            self.store.update_story(story.id, title="  ")
        self.assertEqual(self.store.get_story(story.id).title, "Keep")

    def test_update_story_missing_raises(self) -> None:
        with self.assertRaises(self.storage.StoryNotFoundError):
            self.store.update_story(999, title="Nope")

    def test_delete_story(self) -> None:
        story = self.store.create_story("Gone")
        self.assertIsNone(self.store.delete_story(story.id))
        with self.assertRaises(self.storage.StoryNotFoundError):
            self.store.get_story(story.id)

    def test_delete_story_missing_raises(self) -> None:
        with self.assertRaises(self.storage.StoryNotFoundError):
            self.store.delete_story(999)

    def test_delete_story_cascades_to_characters_and_messages(self) -> None:
        story = self.store.create_story("Cascade")
        other = self.store.create_story("Keep")
        self.store.add_character(story.id, "A")
        self.store.append_message(story.id, "user", "one")
        self.store.add_character(other.id, "B")
        self.store.append_message(other.id, "user", "two")

        self.store.delete_story(story.id)

        self.assertEqual(
            self.rows("SELECT COUNT(*) FROM characters WHERE story_id = ?", (story.id,)),
            [(0,)],
        )
        self.assertEqual(
            self.rows("SELECT COUNT(*) FROM messages WHERE story_id = ?", (story.id,)),
            [(0,)],
        )
        self.assertEqual(len(self.store.list_characters(other.id)), 1)
        self.assertEqual(len(self.store.list_messages(other.id)), 1)


class CharacterTests(StorageTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.story = self.store.create_story("Characters")

    def test_add_character_with_defaults(self) -> None:
        character = self.store.add_character(self.story.id, "Mara")

        self.assertIsInstance(character, self.storage.Character)
        self.assertEqual(character.story_id, self.story.id)
        self.assertEqual(character.name, "Mara")
        self.assertEqual(character.appearance, "")
        self.assertEqual(character.notes, "")
        self.assertIsNone(character.reference_image_path)
        self.assertTrue(character.created_at)

    def test_add_character_with_reference_profile(self) -> None:
        character = self.store.add_character(
            self.story.id,
            "Mara",
            appearance="Tall, red hair, green cloak",
            notes="Innkeeper, secretly a mage",
            reference_image_path="data/refs/mara.png",
        )
        loaded = self.store.list_characters(self.story.id)
        self.assertEqual(loaded, [character])
        self.assertEqual(character.appearance, "Tall, red hair, green cloak")
        self.assertEqual(character.notes, "Innkeeper, secretly a mage")
        self.assertEqual(character.reference_image_path, "data/refs/mara.png")

    def test_add_character_rejects_blank_name(self) -> None:
        for name in ("", "   "):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    self.store.add_character(self.story.id, name)

    def test_add_character_missing_story_raises(self) -> None:
        with self.assertRaises(self.storage.StoryNotFoundError):
            self.store.add_character(999, "Ghost")

    def test_list_characters_in_creation_order_and_scoped_to_story(self) -> None:
        other = self.store.create_story("Other")
        a = self.store.add_character(self.story.id, "A")
        self.store.add_character(other.id, "X")
        b = self.store.add_character(self.story.id, "B")

        self.assertEqual([c.id for c in self.store.list_characters(self.story.id)], [a.id, b.id])

    def test_list_characters_missing_story_raises(self) -> None:
        with self.assertRaises(self.storage.StoryNotFoundError):
            self.store.list_characters(999)

    def test_update_character_changes_only_given_fields(self) -> None:
        c = self.store.add_character(
            self.story.id, "Mara", appearance="old", notes="notes",
            reference_image_path="refs/old.png",
        )

        updated = self.store.update_character(c.id, appearance="new look")

        self.assertEqual(updated.appearance, "new look")
        self.assertEqual(updated.name, "Mara")
        self.assertEqual(updated.notes, "notes")
        self.assertEqual(updated.reference_image_path, "refs/old.png")
        self.assertEqual(self.store.list_characters(self.story.id), [updated])

    def test_update_character_sets_reference_image(self) -> None:
        c = self.store.add_character(self.story.id, "Mara")
        updated = self.store.update_character(c.id, name="Mara II", reference_image_path="refs/new.png")
        self.assertEqual(updated.name, "Mara II")
        self.assertEqual(updated.reference_image_path, "refs/new.png")

    def test_update_character_can_clear_reference_image(self) -> None:
        c = self.store.add_character(self.story.id, "Mara", reference_image_path="refs/a.png")
        updated = self.store.update_character(c.id, reference_image_path=None)
        self.assertIsNone(updated.reference_image_path)

    def test_update_character_rejects_blank_name(self) -> None:
        c = self.store.add_character(self.story.id, "Mara")
        with self.assertRaises(ValueError):
            self.store.update_character(c.id, name=" ")

    def test_update_character_missing_raises(self) -> None:
        with self.assertRaises(self.storage.CharacterNotFoundError):
            self.store.update_character(999, name="Nobody")

    def test_delete_character(self) -> None:
        c = self.store.add_character(self.story.id, "Mara")
        self.assertIsNone(self.store.delete_character(c.id))
        self.assertEqual(self.store.list_characters(self.story.id), [])

    def test_delete_character_missing_raises(self) -> None:
        with self.assertRaises(self.storage.CharacterNotFoundError):
            self.store.delete_character(999)


class MessageTests(StorageTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.story = self.store.create_story("Messages")

    def test_append_message(self) -> None:
        message = self.store.append_message(self.story.id, "user", "Hello there")

        self.assertIsInstance(message, self.storage.Message)
        self.assertEqual(message.story_id, self.story.id)
        self.assertEqual(message.role, "user")
        self.assertEqual(message.content, "Hello there")
        self.assertIsNone(message.image_path)
        self.assertTrue(message.created_at)

    def test_append_message_with_image_path(self) -> None:
        message = self.store.append_message(
            self.story.id, "assistant", "The scene unfolds.", image_path="generated/1.png"
        )
        self.assertEqual(message.image_path, "generated/1.png")
        self.assertEqual(self.store.list_messages(self.story.id), [message])

    def test_append_message_accepts_all_roles(self) -> None:
        for role in ("system", "user", "assistant"):
            with self.subTest(role=role):
                self.assertEqual(self.store.append_message(self.story.id, role, "x").role, role)

    def test_append_message_rejects_invalid_role(self) -> None:
        for role in ("", "narrator", "USER"):
            with self.subTest(role=role):
                with self.assertRaises(ValueError):
                    self.store.append_message(self.story.id, role, "x")

    def test_append_message_rejects_blank_content(self) -> None:
        for content in ("", "   "):
            with self.subTest(content=content):
                with self.assertRaises(ValueError):
                    self.store.append_message(self.story.id, "user", content)
        self.assertEqual(self.store.list_messages(self.story.id), [])

    def test_append_message_missing_story_raises(self) -> None:
        with self.assertRaises(self.storage.StoryNotFoundError):
            self.store.append_message(999, "user", "Hello")

    def test_append_message_bumps_story_updated_at(self) -> None:
        self.execute(
            "UPDATE stories SET updated_at = ? WHERE id = ?",
            ("2000-01-01T00:00:00.000000+00:00", self.story.id),
        )
        self.store.append_message(self.story.id, "user", "Hello")
        self.assertGreater(
            self.store.get_story(self.story.id).updated_at,
            "2000-01-01T00:00:00.000000+00:00",
        )

    def test_list_messages_in_order_and_scoped_to_story(self) -> None:
        other = self.store.create_story("Other")
        m1 = self.store.append_message(self.story.id, "user", "one")
        self.store.append_message(other.id, "user", "elsewhere")
        m2 = self.store.append_message(self.story.id, "assistant", "two")

        self.assertEqual(
            [m.id for m in self.store.list_messages(self.story.id)], [m1.id, m2.id]
        )

    def test_list_messages_missing_story_raises(self) -> None:
        with self.assertRaises(self.storage.StoryNotFoundError):
            self.store.list_messages(999)


class RollbackTests(StorageTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.story = self.store.create_story("Rollback")
        self.messages = [
            self.store.append_message(self.story.id, "user", "one"),
            self.store.append_message(self.story.id, "assistant", "two"),
            self.store.append_message(self.story.id, "user", "three"),
            self.store.append_message(self.story.id, "assistant", "four"),
        ]

    def contents(self, story_id: int | None = None) -> list[str]:
        return [m.content for m in self.store.list_messages(story_id or self.story.id)]

    def test_rollback_deletes_later_messages_and_keeps_target(self) -> None:
        deleted = self.store.rollback_to_message(self.story.id, self.messages[1].id)

        self.assertEqual(deleted, 2)
        self.assertEqual(self.contents(), ["one", "two"])

    def test_rollback_to_first_message(self) -> None:
        deleted = self.store.rollback_to_message(self.story.id, self.messages[0].id)
        self.assertEqual(deleted, 3)
        self.assertEqual(self.contents(), ["one"])

    def test_rollback_to_latest_message_deletes_nothing(self) -> None:
        deleted = self.store.rollback_to_message(self.story.id, self.messages[-1].id)
        self.assertEqual(deleted, 0)
        self.assertEqual(self.contents(), ["one", "two", "three", "four"])

    def test_rollback_does_not_touch_other_stories(self) -> None:
        other = self.store.create_story("Other")
        self.store.append_message(other.id, "user", "keep me")
        self.store.append_message(other.id, "assistant", "keep me too")

        self.store.rollback_to_message(self.story.id, self.messages[0].id)

        self.assertEqual(self.contents(other.id), ["keep me", "keep me too"])

    def test_rollback_persists_after_restart(self) -> None:
        self.store.rollback_to_message(self.story.id, self.messages[2].id)
        reopened = self.reopen()
        self.assertEqual(
            [m.content for m in reopened.list_messages(self.story.id)],
            ["one", "two", "three"],
        )

    def test_rollback_bumps_story_updated_at(self) -> None:
        self.execute(
            "UPDATE stories SET updated_at = ? WHERE id = ?",
            ("2000-01-01T00:00:00.000000+00:00", self.story.id),
        )
        self.store.rollback_to_message(self.story.id, self.messages[1].id)
        self.assertGreater(
            self.store.get_story(self.story.id).updated_at,
            "2000-01-01T00:00:00.000000+00:00",
        )

    def test_new_messages_after_rollback_continue_the_story(self) -> None:
        self.store.rollback_to_message(self.story.id, self.messages[1].id)
        self.store.append_message(self.story.id, "user", "new three")
        self.assertEqual(self.contents(), ["one", "two", "new three"])

    def test_rollback_missing_message_raises(self) -> None:
        with self.assertRaises(self.storage.MessageNotFoundError):
            self.store.rollback_to_message(self.story.id, 999999)
        self.assertEqual(len(self.contents()), 4)

    def test_rollback_message_from_other_story_raises(self) -> None:
        other = self.store.create_story("Other")
        foreign = self.store.append_message(other.id, "user", "foreign")

        with self.assertRaises(self.storage.MessageNotFoundError):
            self.store.rollback_to_message(self.story.id, foreign.id)

        self.assertEqual(len(self.contents()), 4)
        self.assertEqual(self.contents(other.id), ["foreign"])

    def test_rollback_missing_story_raises(self) -> None:
        with self.assertRaises(self.storage.StoryNotFoundError):
            self.store.rollback_to_message(999, self.messages[0].id)


if __name__ == "__main__":
    unittest.main()
