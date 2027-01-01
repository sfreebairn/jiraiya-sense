"""SQLite persistence for stories, characters, and chat messages."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class StoryNotFoundError(LookupError):
    """No story exists with the given id."""


class CharacterNotFoundError(LookupError):
    """No character exists with the given id."""


class MessageNotFoundError(LookupError):
    """No message exists with the given id in the given story."""


@dataclass(frozen=True)
class Story:
    id: int
    title: str
    setup_prompt: str
    story_memory: str
    style: str
    model: str
    created_at: str
    updated_at: str
    story_bible: str = ""
    image_engine: str = ""


@dataclass(frozen=True)
class Character:
    id: int
    story_id: int
    name: str
    appearance: str
    notes: str
    reference_image_path: str | None
    created_at: str


@dataclass(frozen=True)
class PlayerProfile:
    name: str
    role: str
    appearance: str
    notes: str
    reference_image_path: str | None
    updated_at: str
    story_preferences: str = ""


@dataclass(frozen=True)
class Message:
    id: int
    story_id: int
    role: str
    content: str
    image_path: str | None
    created_at: str
    image_prompt: str | None = None
    image_references: str | None = None


_UNSET: Any = object()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class StoryStore:
    """Store story data in a local SQLite database."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS stories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    setup_prompt TEXT NOT NULL DEFAULT '',
                    story_memory TEXT NOT NULL DEFAULT '',
                    style TEXT NOT NULL DEFAULT 'photorealistic',
                    model TEXT NOT NULL DEFAULT '',
                    story_bible TEXT NOT NULL DEFAULT '',
                    image_engine TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS characters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    story_id INTEGER NOT NULL REFERENCES stories(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    appearance TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    role TEXT NOT NULL DEFAULT '',
                    reference_image_path TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    story_id INTEGER NOT NULL REFERENCES stories(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    image_path TEXT,
                    created_at TEXT NOT NULL,
                    image_prompt TEXT,
                    image_references TEXT
                );

                CREATE TABLE IF NOT EXISTS player_profile (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    name TEXT NOT NULL DEFAULT '',
                    role TEXT NOT NULL DEFAULT 'Player',
                    appearance TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    story_preferences TEXT NOT NULL DEFAULT '',
                    reference_image_path TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS image_lab_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    negative_prompt TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    steps INTEGER NOT NULL,
                    cfg REAL NOT NULL,
                    sampler TEXT NOT NULL,
                    scheduler TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    reference_images TEXT NOT NULL,
                    reference_weight REAL NOT NULL,
                    elapsed_seconds REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._migrate_stories(connection)
            self._migrate_messages(connection)
            self._migrate_characters(connection)
            self._migrate_player_profile(connection)

    @staticmethod
    def _migrate_stories(connection: sqlite3.Connection) -> None:
        """Add columns introduced after a database was first created."""
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(stories)")
        }
        if "story_bible" not in columns:
            connection.execute(
                "ALTER TABLE stories ADD COLUMN story_bible TEXT NOT NULL DEFAULT ''"
            )
        if "image_engine" not in columns:
            connection.execute(
                "ALTER TABLE stories ADD COLUMN image_engine TEXT NOT NULL DEFAULT ''"
            )

    @staticmethod
    def _migrate_messages(connection: sqlite3.Connection) -> None:
        """Add columns introduced after a database was first created."""
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(messages)")
        }
        if "image_prompt" not in columns:
            connection.execute("ALTER TABLE messages ADD COLUMN image_prompt TEXT")
        if "image_references" not in columns:
            connection.execute("ALTER TABLE messages ADD COLUMN image_references TEXT")

    @staticmethod
    def _migrate_characters(connection: sqlite3.Connection) -> None:
        """Add internal characters.role column for portrait prompt fallback."""
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(characters)")
        }
        if "role" not in columns:
            connection.execute(
                "ALTER TABLE characters ADD COLUMN role TEXT NOT NULL DEFAULT ''"
            )

    @staticmethod
    def _migrate_player_profile(connection: sqlite3.Connection) -> None:
        """Add global story_preferences column to player_profile."""
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(player_profile)")
        }
        if "story_preferences" not in columns:
            connection.execute(
                "ALTER TABLE player_profile ADD COLUMN story_preferences TEXT NOT NULL DEFAULT ''"
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _story(row: sqlite3.Row) -> Story:
        return Story(
            id=row["id"],
            title=row["title"],
            setup_prompt=row["setup_prompt"],
            story_memory=row["story_memory"],
            style=row["style"],
            model=row["model"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            story_bible=row["story_bible"] if "story_bible" in row.keys() else "",
            image_engine=row["image_engine"] if "image_engine" in row.keys() else "",
        )

    @staticmethod
    def _character(row: sqlite3.Row) -> Character:
        return Character(
            id=row["id"],
            story_id=row["story_id"],
            name=row["name"],
            appearance=row["appearance"],
            notes=row["notes"],
            reference_image_path=row["reference_image_path"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _message(row: sqlite3.Row) -> Message:
        return Message(
            id=row["id"],
            story_id=row["story_id"],
            role=row["role"],
            content=row["content"],
            image_path=row["image_path"],
            created_at=row["created_at"],
            image_prompt=row["image_prompt"] if "image_prompt" in row.keys() else None,
            image_references=(
                row["image_references"] if "image_references" in row.keys() else None
            ),
        )

    @staticmethod
    def _require_story(connection: sqlite3.Connection, story_id: int) -> None:
        if connection.execute(
            "SELECT 1 FROM stories WHERE id = ?", (story_id,)
        ).fetchone() is None:
            raise StoryNotFoundError(f"Story {story_id} not found")

    def create_story(
        self,
        title: str,
        setup_prompt: str = "",
        story_memory: str = "",
        style: str = "photorealistic",
        model: str = "",
        story_bible: str = "",
        image_engine: str = "",
    ) -> Story:
        if not title.strip():
            raise ValueError("title must not be blank")

        now = _now()
        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO stories (
                    title, setup_prompt, story_memory, style, model, story_bible, image_engine, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (title, setup_prompt, story_memory, style, model, story_bible, image_engine, now, now),
            )
            row = connection.execute(
                "SELECT * FROM stories WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
            return self._story(row)

    def list_stories(self) -> list[Story]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM stories ORDER BY updated_at DESC, id DESC"
            ).fetchall()
            return [self._story(row) for row in rows]

    def get_story(self, story_id: int) -> Story:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM stories WHERE id = ?", (story_id,)
            ).fetchone()
            if row is None:
                raise StoryNotFoundError(f"Story {story_id} not found")
            return self._story(row)

    def update_story(
        self,
        story_id: int,
        *,
        title: str | None = None,
        setup_prompt: str | None = None,
        story_memory: str | None = None,
        style: str | None = None,
        model: str | None = None,
        story_bible: str | None = None,
        image_engine: str | None = None,
    ) -> Story:
        if title is not None and not title.strip():
            raise ValueError("title must not be blank")

        updates = {
            "title": title,
            "setup_prompt": setup_prompt,
            "story_memory": story_memory,
            "style": style,
            "model": model,
            "story_bible": story_bible,
            "image_engine": image_engine,
        }
        fields = [(name, value) for name, value in updates.items() if value is not None]
        assignments = [f"{name} = ?" for name, _ in fields]
        assignments.append("updated_at = ?")
        values = [value for _, value in fields]
        values.extend((_now(), story_id))

        with self._connection() as connection:
            cursor = connection.execute(
                f"UPDATE stories SET {', '.join(assignments)} WHERE id = ?", values
            )
            if cursor.rowcount == 0:
                raise StoryNotFoundError(f"Story {story_id} not found")
            row = connection.execute(
                "SELECT * FROM stories WHERE id = ?", (story_id,)
            ).fetchone()
            return self._story(row)

    def delete_story(self, story_id: int) -> None:
        with self._connection() as connection:
            cursor = connection.execute("DELETE FROM stories WHERE id = ?", (story_id,))
            if cursor.rowcount == 0:
                raise StoryNotFoundError(f"Story {story_id} not found")

    def add_character(
        self,
        story_id: int,
        name: str,
        appearance: str = "",
        notes: str = "",
        reference_image_path: str | None = None,
        *,
        role: str = "",
    ) -> Character:
        if not name.strip():
            raise ValueError("name must not be blank")

        with self._connection() as connection:
            self._require_story(connection, story_id)
            cursor = connection.execute(
                """
                INSERT INTO characters (
                    story_id, name, appearance, notes, role, reference_image_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (story_id, name, appearance, notes, role, reference_image_path, _now()),
            )
            row = connection.execute(
                "SELECT * FROM characters WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
            return self._character(row)

    def get_character_role(self, character_id: int) -> str:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT role FROM characters WHERE id = ?",
                (character_id,),
            ).fetchone()
            if row is None:
                return ""
            return row["role"] or ""

    def is_image_referenced(self, filename: str) -> bool:
        with self._connection() as connection:
            in_characters = connection.execute(
                "SELECT 1 FROM characters WHERE reference_image_path = ? LIMIT 1",
                (filename,),
            ).fetchone()
            if in_characters is not None:
                return True
            in_profile = connection.execute(
                "SELECT 1 FROM player_profile WHERE reference_image_path = ? LIMIT 1",
                (filename,),
            ).fetchone()
            return in_profile is not None

    @staticmethod
    def _player_profile(row: sqlite3.Row | None) -> PlayerProfile:
        if row is None:
            return PlayerProfile(
                name="",
                role="Player",
                appearance="",
                notes="",
                reference_image_path=None,
                updated_at="",
                story_preferences="",
            )
        return PlayerProfile(
            name=row["name"],
            role=row["role"] or "Player",
            appearance=row["appearance"],
            notes=row["notes"],
            reference_image_path=row["reference_image_path"],
            updated_at=row["updated_at"],
            story_preferences=(
                row["story_preferences"]
                if "story_preferences" in row.keys()
                else ""
            ),
        )

    def get_player_profile(self) -> PlayerProfile:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM player_profile WHERE id = 1"
            ).fetchone()
            return self._player_profile(row)

    def save_player_profile(
        self,
        *,
        name: str | Any = _UNSET,
        role: str | Any = _UNSET,
        appearance: str | Any = _UNSET,
        notes: str | Any = _UNSET,
        story_preferences: str | Any = _UNSET,
        reference_image_path: str | None | Any = _UNSET,
    ) -> PlayerProfile:
        with self._connection() as connection:
            current = self._player_profile(
                connection.execute(
                    "SELECT * FROM player_profile WHERE id = 1"
                ).fetchone()
            )
            new_name = current.name if name is _UNSET else name.strip()
            raw_role = current.role if role is _UNSET else role.strip()
            new_role = raw_role or "Player"
            new_appearance = (
                current.appearance if appearance is _UNSET else appearance.strip()
            )
            new_notes = current.notes if notes is _UNSET else notes.strip()
            new_prefs = (
                current.story_preferences
                if story_preferences is _UNSET
                else story_preferences.strip()
            )
            new_ref = (
                current.reference_image_path
                if reference_image_path is _UNSET
                else reference_image_path
            )
            now = _now()
            connection.execute(
                """
                INSERT INTO player_profile (
                    id, name, role, appearance, notes, story_preferences, reference_image_path, updated_at
                ) VALUES (1, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    role = excluded.role,
                    appearance = excluded.appearance,
                    notes = excluded.notes,
                    story_preferences = excluded.story_preferences,
                    reference_image_path = excluded.reference_image_path,
                    updated_at = excluded.updated_at
                """,
                (new_name, new_role, new_appearance, new_notes, new_prefs, new_ref, now),
            )
            row = connection.execute(
                "SELECT * FROM player_profile WHERE id = 1"
            ).fetchone()
            return self._player_profile(row)

    def set_player_profile_portrait(
        self, reference_image_path: str | None
    ) -> PlayerProfile:
        return self.save_player_profile(reference_image_path=reference_image_path)

    def list_characters(self, story_id: int) -> list[Character]:
        with self._connection() as connection:
            self._require_story(connection, story_id)
            rows = connection.execute(
                "SELECT * FROM characters WHERE story_id = ? ORDER BY id ASC",
                (story_id,),
            ).fetchall()
            return [self._character(row) for row in rows]

    def update_character(
        self,
        character_id: int,
        *,
        name: str | None = None,
        appearance: str | None = None,
        notes: str | None = None,
        reference_image_path: str | None | Any = _UNSET,
    ) -> Character:
        if name is not None and not name.strip():
            raise ValueError("name must not be blank")

        updates = {
            "name": name,
            "appearance": appearance,
            "notes": notes,
        }
        fields = [(key, value) for key, value in updates.items() if value is not None]
        if reference_image_path is not _UNSET:
            fields.append(("reference_image_path", reference_image_path))
        if not fields:
            with self._connection() as connection:
                row = connection.execute(
                    "SELECT * FROM characters WHERE id = ?", (character_id,)
                ).fetchone()
                if row is None:
                    raise CharacterNotFoundError(
                        f"Character {character_id} not found"
                    )
                return self._character(row)

        assignments = [f"{key} = ?" for key, _ in fields]
        values = [value for _, value in fields]
        values.append(character_id)
        with self._connection() as connection:
            cursor = connection.execute(
                f"UPDATE characters SET {', '.join(assignments)} WHERE id = ?",
                values,
            )
            if cursor.rowcount == 0:
                raise CharacterNotFoundError(f"Character {character_id} not found")
            row = connection.execute(
                "SELECT * FROM characters WHERE id = ?", (character_id,)
            ).fetchone()
            return self._character(row)

    def delete_character(self, character_id: int) -> None:
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM characters WHERE id = ?", (character_id,)
            )
            if cursor.rowcount == 0:
                raise CharacterNotFoundError(f"Character {character_id} not found")

    def append_message(
        self,
        story_id: int,
        role: str,
        content: str,
        image_path: str | None = None,
    ) -> Message:
        if role not in ("system", "user", "assistant"):
            raise ValueError("role must be system, user, or assistant")
        if not content.strip():
            raise ValueError("content must not be blank")

        with self._connection() as connection:
            self._require_story(connection, story_id)
            cursor = connection.execute(
                """
                INSERT INTO messages (story_id, role, content, image_path, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (story_id, role, content, image_path, _now()),
            )
            connection.execute(
                "UPDATE stories SET updated_at = ? WHERE id = ?",
                (_now(), story_id),
            )
            row = connection.execute(
                "SELECT * FROM messages WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
            return self._message(row)

    def list_messages(self, story_id: int) -> list[Message]:
        with self._connection() as connection:
            self._require_story(connection, story_id)
            rows = connection.execute(
                "SELECT * FROM messages WHERE story_id = ? ORDER BY id ASC",
                (story_id,),
            ).fetchall()
            return [self._message(row) for row in rows]

    def update_message(
        self,
        story_id: int,
        message_id: int,
        content: str,
    ) -> Message:
        """Update the text content of an existing message in a story."""
        if not content.strip():
            raise ValueError("content must not be blank")

        with self._connection() as connection:
            self._require_story(connection, story_id)
            cursor = connection.execute(
                "UPDATE messages SET content = ? WHERE story_id = ? AND id = ?",
                (content, story_id, message_id),
            )
            if cursor.rowcount == 0:
                raise MessageNotFoundError(
                    f"Message {message_id} not found in story {story_id}"
                )
            connection.execute(
                "UPDATE stories SET updated_at = ? WHERE id = ?",
                (_now(), story_id),
            )
            row = connection.execute(
                "SELECT * FROM messages WHERE story_id = ? AND id = ?",
                (story_id, message_id),
            ).fetchone()
            return self._message(row)

    def edit_message_and_append_reply(
        self,
        story_id: int,
        message_id: int,
        content: str,
        reply: str,
    ) -> tuple[Message, Message]:
        """Atomically edit a message, roll back later messages, and append a reply."""
        if not content.strip():
            raise ValueError("content must not be blank")
        if not reply.strip():
            raise ValueError("reply must not be blank")

        now = _now()
        with self._connection() as connection:
            self._require_story(connection, story_id)
            cursor = connection.execute(
                "UPDATE messages SET content = ? WHERE story_id = ? AND id = ?",
                (content, story_id, message_id),
            )
            if cursor.rowcount == 0:
                raise MessageNotFoundError(
                    f"Message {message_id} not found in story {story_id}"
                )
            connection.execute(
                "DELETE FROM messages WHERE story_id = ? AND id > ?",
                (story_id, message_id),
            )
            reply_cursor = connection.execute(
                """
                INSERT INTO messages (story_id, role, content, image_path, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (story_id, "assistant", reply, None, _now()),
            )
            connection.execute(
                "UPDATE stories SET updated_at = ? WHERE id = ?",
                (now, story_id),
            )
            user_row = connection.execute(
                "SELECT * FROM messages WHERE story_id = ? AND id = ?",
                (story_id, message_id),
            ).fetchone()
            reply_row = connection.execute(
                "SELECT * FROM messages WHERE id = ?",
                (reply_cursor.lastrowid,),
            ).fetchone()
            return self._message(user_row), self._message(reply_row)

    def set_message_image(
        self,
        story_id: int,
        message_id: int,
        image_path: str,
        image_prompt: str | None | Any = _UNSET,
        image_references: str | None | Any = _UNSET,
    ) -> Message:
        """Save the generated image filename and optional prompt/reference metadata."""
        assignments = ["image_path = ?"]
        values: list[Any] = [image_path]
        if image_prompt is not _UNSET:
            assignments.append("image_prompt = ?")
            values.append(image_prompt)
        if image_references is not _UNSET:
            assignments.append("image_references = ?")
            values.append(image_references)
        values.extend((story_id, message_id))
        with self._connection() as connection:
            self._require_story(connection, story_id)
            cursor = connection.execute(
                f"UPDATE messages SET {', '.join(assignments)} "
                "WHERE story_id = ? AND id = ?",
                values,
            )
            if cursor.rowcount == 0:
                raise MessageNotFoundError(
                    f"Message {message_id} not found in story {story_id}"
                )
            row = connection.execute(
                "SELECT * FROM messages WHERE story_id = ? AND id = ?",
                (story_id, message_id),
            ).fetchone()
            return self._message(row)

    def create_image_lab_run(
        self,
        *,
        filename: str,
        engine: str,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        steps: int,
        cfg: float,
        sampler: str,
        scheduler: str,
        seed: int,
        reference_images: list[str],
        reference_weight: float,
        elapsed_seconds: float,
    ) -> dict:
        created_at = _now()
        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO image_lab_runs (
                    filename, engine, prompt, negative_prompt, width, height,
                    steps, cfg, sampler, scheduler, seed, reference_images,
                    reference_weight, elapsed_seconds, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    filename,
                    engine,
                    prompt,
                    negative_prompt,
                    width,
                    height,
                    steps,
                    cfg,
                    sampler,
                    scheduler,
                    seed,
                    json.dumps(reference_images),
                    reference_weight,
                    elapsed_seconds,
                    created_at,
                ),
            )
            row = connection.execute(
                "SELECT * FROM image_lab_runs WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
            return self._image_lab_run(row)

    @staticmethod
    def _image_lab_run(row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "filename": row["filename"],
            "url": f"/api/images/{row['filename']}",
            "engine": row["engine"],
            "prompt": row["prompt"],
            "negative_prompt": row["negative_prompt"],
            "width": row["width"],
            "height": row["height"],
            "steps": row["steps"],
            "cfg": row["cfg"],
            "sampler": row["sampler"],
            "scheduler": row["scheduler"],
            "seed": row["seed"],
            "reference_images": json.loads(row["reference_images"]),
            "reference_weight": row["reference_weight"],
            "elapsed_seconds": row["elapsed_seconds"],
            "created_at": row["created_at"],
        }

    def list_image_lab_runs(self, limit: int = 50) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM image_lab_runs ORDER BY id DESC LIMIT ?",
                (min(max(int(limit), 0), 50),),
            ).fetchall()
            return [self._image_lab_run(row) for row in rows]

    def delete_image_lab_run(self, run_id: int) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM image_lab_runs WHERE id = ?", (run_id,)
            )
            return cursor.rowcount > 0

    def rollback_to_message(self, story_id: int, message_id: int) -> int:
        with self._connection() as connection:
            self._require_story(connection, story_id)
            target = connection.execute(
                "SELECT 1 FROM messages WHERE story_id = ? AND id = ?",
                (story_id, message_id),
            ).fetchone()
            if target is None:
                raise MessageNotFoundError(
                    f"Message {message_id} not found in story {story_id}"
                )
            cursor = connection.execute(
                "DELETE FROM messages WHERE story_id = ? AND id > ?",
                (story_id, message_id),
            )
            connection.execute(
                "UPDATE stories SET updated_at = ? WHERE id = ?",
                (_now(), story_id),
            )
            return cursor.rowcount
