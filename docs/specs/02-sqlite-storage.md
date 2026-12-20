# Spec 02: SQLite Story and Message Persistence (Issue #2)

Milestone 1: Core LAN Server & Local LLM Chat.

This spec is written for a TDD workflow. The failing tests in
`tests/test_sqlite_storage.py` define the expected behavior. Implement the
code below until every test passes. **Do not change the tests** to make them
pass; if a test looks wrong, discuss it first.

## Goal

Store stories, per-story character reference profiles, and chat messages in a
local SQLite database, including an atomic rollback to any earlier message.
This is the storage layer behind the chat UI, Story Memory, character
consistency, and the Rollback control.

## Constraints

- Python standard library only (`sqlite3`, `dataclasses`, `datetime`,
  `pathlib`). No new dependencies.
- Python 3.10+ compatible, runs on Windows.
- Tests use `tempfile.TemporaryDirectory()` and never touch the real
  `data/` folder.

## Files to create

- `app/storage/__init__.py`: may be empty, or re-export the public names.
- `app/storage/sqlite.py`: everything described below.

Do not change `app/main.py` in this issue. The API and UI wiring come later.

---

## 1. Exceptions

```python
class StoryNotFoundError(LookupError):
    """No story exists with the given id."""


class CharacterNotFoundError(LookupError):
    """No character exists with the given id."""


class MessageNotFoundError(LookupError):
    """No message exists with the given id in the given story."""
```

## 2. Dataclasses

Use `@dataclass(frozen=True)`.

```python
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
class Message:
    id: int
    story_id: int
    role: str
    content: str
    image_path: str | None
    created_at: str
```

## 3. Timestamps

- Store timestamps as UTC ISO 8601 strings with a fixed width, for example
  `2026-12-20T19:30:45.123456+00:00`, from
  `datetime.now(timezone.utc).isoformat(timespec="microseconds")`.
- The fixed width matters: `list_stories` sorts by `updated_at` as text, so
  every timestamp must have the same format.
- If two updates land in the same microsecond, ordering falls back to
  `id DESC`, which the tests rely on.

## 4. Database schema

Create these tables if they do not exist (idempotent, so opening an existing
database keeps its data):

```sql
CREATE TABLE IF NOT EXISTS stories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    setup_prompt TEXT NOT NULL DEFAULT '',
    story_memory TEXT NOT NULL DEFAULT '',
    style TEXT NOT NULL DEFAULT 'photorealistic',
    model TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS characters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    story_id INTEGER NOT NULL REFERENCES stories(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    appearance TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    reference_image_path TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    story_id INTEGER NOT NULL REFERENCES stories(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    image_path TEXT,
    created_at TEXT NOT NULL
);
```

Column names must match exactly, because the tests read and write some
columns directly with `sqlite3`.

## 5. Class `StoryStore`

```python
class StoryStore:
    def __init__(self, db_path: str | Path) -> None: ...
```

- Convert `db_path` to `Path` and create its parent directories
  (`path.parent.mkdir(parents=True, exist_ok=True)`) if needed.
- Every connection must run `PRAGMA foreign_keys = ON` so cascading deletes
  work. SQLite turns foreign keys off by default on each new connection.
- Create the tables (section 4) during `__init__`.
- Recommended: open a new connection per operation (for example with a small
  helper or context manager) and use `with connection:` for transactions.
  Always close connections, so Windows does not keep the database file locked.

"Blank" below means an empty string or only whitespace.

### Stories

#### `create_story(title, setup_prompt="", story_memory="", style="photorealistic", model="") -> Story`

- If `title` is blank, raise `ValueError`.
- Insert the row with `created_at = updated_at = now`.
- Return the created `Story`.

#### `list_stories() -> list[Story]`

- Return all stories ordered by `updated_at DESC, id DESC` (most recently
  updated first).

#### `get_story(story_id) -> Story`

- Return the story, or raise `StoryNotFoundError` if it does not exist.

#### `update_story(story_id, *, title=None, setup_prompt=None, story_memory=None, style=None, model=None) -> Story`

- Only keyword arguments after `story_id`.
- Update only the fields that are not `None`.
- If `title` is provided and blank, raise `ValueError`.
- Always set `updated_at` to now, even if no fields are given.
- Raise `StoryNotFoundError` if the story does not exist.
- Return the updated `Story`.

#### `delete_story(story_id) -> None`

- Delete the story. Its characters and messages are deleted too by
  `ON DELETE CASCADE` (this requires foreign keys to be enabled).
- Raise `StoryNotFoundError` if the story does not exist.

### Characters

#### `add_character(story_id, name, appearance="", notes="", reference_image_path=None) -> Character`

- If `name` is blank, raise `ValueError`.
- Raise `StoryNotFoundError` if the story does not exist.
- Return the created `Character`.

#### `list_characters(story_id) -> list[Character]`

- Raise `StoryNotFoundError` if the story does not exist.
- Return the story's characters ordered by `id ASC`.

#### `update_character(character_id, *, name=None, appearance=None, notes=None, reference_image_path=_UNSET) -> Character`

- Raise `CharacterNotFoundError` if the character does not exist.
- `name`, `appearance`, `notes`: update only when not `None`. If
  `name` is provided and blank, raise `ValueError`.
- `reference_image_path` needs three states, so its default is a private
  sentinel, **not** `None`:

  ```python
  _UNSET: Any = object()
  ```

  - omitted (`_UNSET`): leave the stored value unchanged.
  - a string: store that path.
  - `None`: clear the stored value (set the column to `NULL`).
- Return the updated `Character`.

#### `delete_character(character_id) -> None`

- Delete the character, or raise `CharacterNotFoundError` if it does not
  exist.

### Messages

#### `append_message(story_id, role, content, image_path=None) -> Message`

- If `role` is not one of `"system"`, `"user"`, `"assistant"`, raise
  `ValueError`.
- If `content` is blank, raise `ValueError`.
- Raise `StoryNotFoundError` if the story does not exist.
- Insert the message and set the story's `updated_at` to now, in the same
  transaction.
- Return the created `Message`.

#### `list_messages(story_id) -> list[Message]`

- Raise `StoryNotFoundError` if the story does not exist.
- Return the story's messages ordered by `id ASC` (oldest first).

#### `rollback_to_message(story_id, message_id) -> int`

- Raise `StoryNotFoundError` if the story does not exist.
- Raise `MessageNotFoundError` if no message with `message_id` exists
  **in this story**. A message id that belongs to a different story counts as
  not found.
- In a single transaction:
  - `DELETE FROM messages WHERE story_id = ? AND id > ?`
  - update the story's `updated_at` to now.
- Keep `message_id` itself and all earlier messages.
- Return the number of deleted messages (`0` if `message_id` was already
  the latest message).

---

## 6. Acceptance

Run from the project folder:

```bat
cd jiraiya-sense
.venv\Scripts\python -m unittest discover -s tests -v
```

Done when every test passes, including `tests/test_baseline.py`, with no
changes to the test files.
