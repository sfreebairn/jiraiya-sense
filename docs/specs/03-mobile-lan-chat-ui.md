# Spec 03: Mobile-first LAN Chat UI (Issue #3)

Milestone 1: Core LAN Server & Local LLM Chat.

This spec is written for a TDD workflow. The failing tests in
`tests/test_mobile_chat_ui.py` define the expected behavior. Implement the
code below until every test passes. **Do not change the tests** to make them
pass; if a test looks wrong, discuss it first.

## Goal

Replace the placeholder shell at `/` with a mobile-first chat UI that works
well in a phone browser over the LAN, backed by new story, chat, and rollback
API routes that use the Ollama adapter (`app/llm/ollama.py`) and SQLite
storage (`app/storage/sqlite.py`).

## Constraints

- No new dependencies. Python standard library, FastAPI, and the existing
  packages in `requirements.txt` only.
- The UI is vanilla HTML, CSS, and JavaScript served by FastAPI. No npm,
  bundler, Node, frameworks, or web fonts.
- **Zero external URLs.** The UI must work 100% offline on the LAN, so no
  CDN scripts, no Google Fonts, and no `http://` or `https://` links in
  `app/static/`.
- Python 3.10+ compatible, runs on Windows.
- Tests use `tempfile.TemporaryDirectory()` and a fake Ollama client. They
  make no network calls and never touch the real `data/` folder.
- All 136 existing tests must keep passing, including
  `tests/test_baseline.py` (see "Keep the baseline green" below).

## Scope

In scope:

- Settings: the SQLite database path.
- `create_app` wiring for the story store and static files.
- REST routes for stories, sending a chat message, and rollback.
- Mobile-first dark UI: story list, new story form, chat view, composer,
  rollback control, delete story.

Out of scope (later work):

- Streaming replies (SSE). Replies are sent as one full response for now.
- Character editor UI and character API routes. Saved characters are still
  read and included in the LLM context and in `GET /api/stories/{story_id}`.
- "Surprise me" story generation.
- Image generation and the VRAM handoff.

## Files to change

- `app/config.py`: add `db_path`.
- `app/main.py`: `story_store` wiring, static mount, new routes.
- `app/static/index.html`: the chat UI page.

## Files to create

- `app/static/styles.css`
- `app/static/app.js`

---

## 1. Settings: `db_path`

`app/config.py` has no database path yet. Add one field to `Settings`:

```python
@dataclass(frozen=True)
class Settings:
    ...
    data_dir: str = "data"
    db_path: str = "data/jiraiya_sense.db"
```

- Add `db_path` **after** `data_dir` with a default, so existing
  `Settings(...)` calls keep working.
- In `load_settings()`, read it from the `JIRAIYA_DB_PATH` environment
  variable with `_env("JIRAIYA_DB_PATH", Settings.db_path)`. A missing or
  blank value falls back to `"data/jiraiya_sense.db"`.
- `test_baseline.py` compares `load_settings()` with
  `Settings(host=..., ..., data_dir="data")`. Because `db_path` has the
  same default on both sides, that test still passes. Do not change the
  baseline test.

## 2. `app/main.py` wiring

### `create_app`

```python
def create_app(
    settings: Settings | None = None,
    ollama_client: OllamaClient | None = None,
    story_store: StoryStore | None = None,
) -> FastAPI: ...
```

- Keep the existing `settings` and `ollama_client` behavior.
- If `story_store` is `None`, create
  `StoryStore(app.state.settings.db_path)`.
- Store it as `app.state.story_store`.
- Import from `app.storage` (for example `from app.storage import StoryStore`).

### Static files

- Mount the static folder at `/static`:

  ```python
  from fastapi.staticfiles import StaticFiles

  app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
  ```

- Keep `GET /` returning `app/static/index.html` with `HTMLResponse`,
  exactly as today. `StaticFiles` needs no extra dependency (starlette
  ships with FastAPI).

### Keep the baseline green

`tests/test_baseline.py` checks that `GET /` returns `text/html` and
contains `Jiraiya Sense`, `name="viewport"`, `width=device-width`,
`color-scheme: dark`, and `/api/health`. The new `index.html` must keep
all of these. The easiest way: keep `color-scheme: dark` in a small inline
`<style>` block in `index.html`, and keep a small status element that
fetches `/api/health` (for example in the header or story drawer).

### Existing routes stay the same

`GET /api/health`, `GET /api/models`, and `POST /api/chat` keep their
current behavior.

## 3. JSON shapes

Convert dataclasses with `dataclasses.asdict(...)`, with one rename for
stories: the stored `style` field is exposed as `visual_style`.

**Story**

```json
{
  "id": 1,
  "title": "Rainy Mountain Town",
  "setup_prompt": "You are a tavern keeper...",
  "story_memory": "",
  "visual_style": "photorealistic",
  "model": "",
  "created_at": "2026-12-20T21:00:00.000000+00:00",
  "updated_at": "2026-12-20T21:00:00.000000+00:00"
}
```

**Character** (unchanged field names)

```json
{"id": 1, "story_id": 1, "name": "Eldric", "appearance": "...", "notes": "...", "reference_image_path": null, "created_at": "..."}
```

**Message** (unchanged field names)

```json
{"id": 1, "story_id": 1, "role": "user", "content": "Hello", "image_path": null, "created_at": "..."}
```

Errors use FastAPI's normal shape: `{"detail": "..."}`.

"Blank" means missing, `null`, empty, or only whitespace.

## 4. Story routes

### `GET /api/stories`

- `200 OK`: `{"stories": [...]}`, each story as in section 3.
- Ordered newest `updated_at` first (`StoryStore.list_stories()`).
- Empty database: `{"stories": []}`.

### `POST /api/stories`

- Body: `{"title": str, "setup_prompt"?: str, "story_memory"?: str, "visual_style"?: str, "model"?: str}`.
- Defaults when omitted or `null`: `setup_prompt=""`,
  `story_memory=""`, `visual_style="photorealistic"`, `model=""`.
- If `title` is missing, `null`, or not a string, FastAPI returns `422`.
- If `title` is blank, return `400`.
- `201 Created`: `{"story": {...}}`.
- Call `create_story(title, setup_prompt=..., story_memory=..., style=visual_style, model=...)`.

### `GET /api/stories/{story_id}`

- `200 OK`: `{"story": {...}, "characters": [...], "messages": [...]}`.
  Characters and messages are in `id ASC` order.
- `404` if the story does not exist (`StoryNotFoundError`).

### `PATCH /api/stories/{story_id}`

- Body: any of `{"title", "setup_prompt", "story_memory", "visual_style", "model"}`.
- Update only the fields present in the body and not `null`.
- Map `visual_style` to `style` when calling `update_story`.
- `404` if the story does not exist. Check this before validating the
  title, so a missing story is always `404`.
- `400` if `title` is present and blank.
- `200 OK`: `{"story": {...}}`.

### `DELETE /api/stories/{story_id}`

- Deletes the story and, by cascade, its characters and messages.
- `200 OK`: `{"deleted": true, "story_id": <story_id>}`.
- `404` if the story does not exist.

## 5. Chat route

### `POST /api/stories/{story_id}/messages`

Body: `{"content": str, "model"?: str, "options"?: object}`.

Checks, in this order:

1. `404` if the story does not exist.
2. `400` if `content` is blank. (If `content` is missing, `422` from
   FastAPI is fine.)
3. Resolve the model, treating blank values as not set:
   1. request `model`
   2. `story.model`
   3. `settings.ollama_model`
   
   If none is set, return `400`.

Build the Ollama message list:

1. **Optional system message.** Build it from these sections, skipping blank
   ones, joined with `"\n\n"`:
   1. `story.setup_prompt` (stripped)
   2. `"Story memory:\n" + story.story_memory.strip()` if `story_memory`
      is not blank
   3. The story's characters, if any, as
      `"Characters:\n"` followed by one line per character in `id ASC`
      order:
      - `"- " + name`
      - add `": " + appearance.strip()` if `appearance` is not blank
      - add `" (" + notes.strip() + ")"` if `notes` is not blank
      
      Example: `"- Eldric: Grizzled innkeeper (Knows every rumor)"`
   4. `"Visual style: " + story.style.strip()` if `style` is not blank.
   
   If at least one section exists, the first message is
   `{"role": "system", "content": <sections joined>}`. If every section is
   blank, send no system message.
2. The story's saved messages, oldest first, as
   `{"role": message.role, "content": message.content}`.
3. The new user message: `{"role": "user", "content": content}`. The
   content is sent as received.

Call Ollama **before saving anything**:

```python
reply = app.state.ollama_client.chat(
    model=used_model, messages=ollama_messages, options=request.options
)
```

- `OllamaConnectionError` -> `503`, detail `str(exc)`.
- `OllamaError` -> `502`, detail `str(exc)`.
- If `reply` is blank (empty or only whitespace), treat it as an Ollama
  error: `502`.
- On any of these failures, **nothing is saved**. The story's messages stay
  exactly as they were, so a failed GPU or Ollama call never leaves a
  half-turn in the story.

On success, save both messages, in order:

```python
user_message = store.append_message(story_id, "user", content)
assistant_message = store.append_message(story_id, "assistant", reply)
```

`201 Created`:

```json
{
  "story": {...},
  "model": "<used_model>",
  "user_message": {...},
  "assistant_message": {...}
}
```

`story` is the story re-read after saving, so its `updated_at` is current.

## 6. Rollback route

### `POST /api/stories/{story_id}/rollback`

- Body: `{"message_id": int}`.
- Call `story_store.rollback_to_message(story_id, message_id)`. This keeps
  `message_id` and deletes every later message in that story.
- `200 OK`: `{"story": {...}, "messages": [...]}` with the remaining
  messages, oldest first.
- `404` if the story does not exist (`StoryNotFoundError`), or if the
  message does not exist in this story (`MessageNotFoundError`). A message
  id from another story counts as not found.

## 7. Mobile-first dark LAN web UI

Files: `app/static/index.html`, `app/static/styles.css`,
`app/static/app.js`. `index.html` loads the CSS with
`<link rel="stylesheet" href="/static/styles.css">` and the script with
`<script src="/static/app.js" defer></script>` (or at the end of `body`).

### Look and feel

- Mobile-first responsive layout: keep
  `<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">`.
- Dark theme, reusing the baseline palette (`--bg: #14121a`,
  `--panel: #1e1b28`, `--accent: #c084fc`, and so on), with
  `color-scheme: dark`.
- Safe-area insets: pad the header and composer with
  `env(safe-area-inset-top)` / `env(safe-area-inset-bottom)`.
- Touch targets at least 44px tall. Readable system font stack
  (`system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`).
- On wide screens (for example `min-width: 800px`), the story list can be a
  fixed sidebar; on phones it is a drawer or a top switcher.

### Required element ids

The tests and the script rely on these ids:

| id | Element |
| --- | --- |
| `story-list` | Container listing stories from `GET /api/stories` |
| `new-story-button` | Opens the new story form |
| `new-story-form` | Form with the fields below |
| `story-title-input` | New story title |
| `setup-prompt-input` | New story setup prompt (`<textarea>`) |
| `visual-style-select` | Visual style (`photorealistic`, `anime`, `digital-art`, `oil-painting`, `watercolor`) |
| `model-select` | Model, filled from `GET /api/models` |
| `delete-story-button` | Deletes the open story (confirm first) |
| `chat-transcript` | User and assistant message bubbles, oldest first |
| `message-input` | Composer `<textarea>` |
| `send-button` | Sends the composer text |
| `error-banner` | Inline error message, hidden when there is no error |
| `status-text` | Small `/api/health` status text (keeps the baseline check) |

### Behavior (`app/static/app.js`)

- On load: fetch `GET /api/stories` and render the list (title, newest
  first). Fetch `GET /api/models` and fill `model-select`, selecting
  `default_model` when it is in the list. If `/api/models` fails, leave
  the selector with a "Default model" empty option and do not block the UI.
- Tapping a story loads `GET /api/stories/{id}` and renders its messages.
- New story form: `POST /api/stories` with `title`, `setup_prompt`,
  `visual_style`, and `model` (omit `model` if none selected). Then open
  the new story and refresh the list.
- Delete story: `confirm(...)`, then `DELETE /api/stories/{id}`, then
  refresh the list.
- Composer: sticky at the bottom. Send on the Send button. Clear the
  textarea after a successful send. `POST /api/stories/{id}/messages` with
  `{"content": ...}`.
- While waiting for the reply: disable the textarea and Send button and show
  a loading indicator (for example a "Writing..." bubble). Re-enable after.
- Render replies by setting `textContent` (never `innerHTML` with story
  text), so story content cannot inject HTML.
- Auto-scroll the transcript to the newest message after rendering.
- Each message bubble has a "Rollback here" action. After `confirm(...)`,
  call `POST /api/stories/{id}/rollback` with
  `{"message_id": <id>}` and re-render the returned messages.
- If any request fails, show the response `detail` (or a short fallback
  message) in `error-banner`. Hide the banner on the next successful
  request. If sending fails, keep the typed text in the composer.
- With no story open, show an empty state inviting the user to create or pick
  a story.

---

## 8. Acceptance

Run from the project folder:

```bat
cd jiraiya-sense
.venv\Scripts\python -m unittest discover -s tests -v
```

Done when every test passes, including the 136 existing tests, with no
changes to the test files.

Manual check on the LAN:

```bat
cd jiraiya-sense
.venv\Scripts\python -m app.main
```

Then open `http://<PC-LAN-IP>:8000` on the phone, create a story, and chat
with the local model.
