# Spec 05: Character Profiles and Story Memory Editor UI

Issue: #10 Add character profiles and Story Memory editor UI
Milestone 2: Narrative Roleplay Engine

## 1. Goal

Sean can view and edit a story's pinned **Story Memory**, its setup, its
visual style, and its **character reference profiles** from his phone,
without leaving the chat. Everything stays local: SQLite on the PC, the
phone on the LAN, no new third-party dependencies.

## 2. Scope

1. Character REST CRUD routes under \`/api/stories/{story_id}/characters\`
   in \`app/main.py\`, backed by the existing \`StoryStore\` character methods.
2. An in-chat **Memory & Cast** panel in \`app/static/index.html\`,
   \`app/static/styles.css\`, and \`app/static/app.js\` with:
   - a Story Memory & Setup form that saves via the existing
     \`PATCH /api/stories/{story_id}\` route;
   - a Characters list with Edit and Delete, plus an Add / Edit form.

Out of scope: "Surprise me" (#11), image generation / reference image
upload (Milestone 3), changing \`app/storage/\`.

Do **not** change anything in \`tests/\` or \`app/storage/\`. All 249 existing
tests must stay green.

## 3. Existing storage facts (do not change)

\`StoryStore\` already provides:

- \`add_character(story_id, name, appearance="", notes="", reference_image_path=None) -> Character\`
  raises \`StoryNotFoundError\` if the story is missing and \`ValueError\` if
  \`name\` is blank.
- \`list_characters(story_id) -> list[Character]\` returns characters ordered
  by \`id ASC\`; raises \`StoryNotFoundError\` if the story is missing.
- \`update_character(character_id, *, name=None, appearance=None, notes=None, reference_image_path=_UNSET) -> Character\`
  updates \`name\`/\`appearance\`/\`notes\` only when not \`None\`;
  \`reference_image_path\` is updated only when passed (passing \`None\` clears
  it to SQL NULL). Raises \`CharacterNotFoundError\` if missing and
  \`ValueError\` if \`name\` is blank.
- \`delete_character(character_id) -> None\` raises \`CharacterNotFoundError\`.

**Field name note:** the character "description" is stored and exposed as
\`notes\` (see \`docs/specs/02-sqlite-storage.md\` and the character JSON in
\`docs/specs/03-mobile-lan-chat-ui.md\`, which
\`GET /api/stories/{story_id}\` already returns). The API keeps the existing
field name \`notes\` so existing tests stay green. In the UI the field is
labelled "Description".

\`CharacterNotFoundError\` and \`StoryNotFoundError\` are exported from
\`app.storage\`.

**Character JSON** (same shape as \`GET /api/stories/{story_id}\`):

\`\`\`json
{"id": 1, "story_id": 1, "name": "Eldric", "appearance": "Grizzled innkeeper", "notes": "Knows every rumor", "reference_image_path": null, "created_at": "..."}
\`\`\`

Use \`asdict(character)\` to build it.

## 4. Character REST API routes (\`app/main.py\`)

Add Pydantic request models, e.g.:

\`\`\`python
class CreateCharacterRequest(BaseModel):
    name: str
    appearance: str | None = None
    notes: str | None = None
    reference_image_path: str | None = None


class UpdateCharacterRequest(BaseModel):
    name: str | None = None
    appearance: str | None = None
    notes: str | None = None
    reference_image_path: str | None = None
\`\`\`

Error conventions match the existing story routes: errors are
\`HTTPException\` with \`{"detail": "..."}\`.

### 4.1 \`GET /api/stories/{story_id}/characters\`

- \`200 OK\`: \`{"characters": [...]}\` in creation order (\`id ASC\`), only
  characters belonging to \`story_id\`. Empty list if none.
- \`404\` if the story does not exist (\`StoryNotFoundError\`).

### 4.2 \`POST /api/stories/{story_id}/characters\`

- Body: \`{"name": ..., "appearance"?: ..., "notes"?: ..., "reference_image_path"?: ...}\`.
- \`201 Created\`: \`{"character": {...}}\`.
- Defaults: \`appearance\` and \`notes\` default to \`""\` (treat missing or
  \`null\` as \`""\`); \`reference_image_path\` defaults to \`null\`.
- \`404\` if the story does not exist.
- \`400\` if \`name\` is blank or whitespace-only (\`ValueError\` from the store,
  or check it in the route). A missing \`name\` key is a Pydantic \`422\`.

### 4.3 \`PATCH /api/stories/{story_id}/characters/{character_id}\`

- Body: any subset of \`{"name", "appearance", "notes", "reference_image_path"}\`.
- Partial update: omitted fields are left unchanged. \`null\` for \`name\`,
  \`appearance\`, or \`notes\` is also treated as "leave unchanged".
- \`reference_image_path\`: if the key is **explicitly present** in the JSON
  body with value \`null\`, clear it to \`null\`. If it is omitted, leave it
  unchanged. Use \`"reference_image_path" in request.model_fields_set\`
  (Pydantic v2) to tell the two apart, and pass the value (possibly
  \`None\`) to \`store.update_character(..., reference_image_path=...)\` only
  when present.
- An empty body \`{}\` returns \`200\` with the unchanged character.
- \`200 OK\`: \`{"character": {...}}\` (the updated character).
- \`400\` if \`name\` is present and blank/whitespace-only.
- \`404\` if the story does not exist, the character does not exist, **or the
  character does not belong to \`story_id\`**.

### 4.4 \`DELETE /api/stories/{story_id}/characters/{character_id}\`

- \`200 OK\`: \`{"deleted": true, "character_id": <character_id>}\`.
- \`404\` if the story does not exist, the character does not exist, or the
  character does not belong to \`story_id\`.

### 4.5 Cross-story guard (required)

\`update_character\` and \`delete_character\` act on \`character_id\` alone, so
**before** updating or deleting, verify the character belongs to the story
in the URL. For example:

\`\`\`python
def _require_character_in_story(story_id: int, character_id: int):
    store = app.state.story_store
    try:
        characters = store.list_characters(story_id)  # raises StoryNotFoundError
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    for character in characters:
        if character.id == character_id:
            return character
    raise HTTPException(
        status_code=404,
        detail=f"Character {character_id} not found in story {story_id}",
    )
\`\`\`

A request like \`PATCH /api/stories/A/characters/<B's character>\` must
return \`404\` and must **not** modify or delete Story B's character.

### 4.6 Prompt integration (already implemented; must keep working)

\`build_story_messages\` already adds \`"Story memory:\\n" + story_memory\` and a
\`"Characters:"\` section (\`- name: appearance (notes)\`) to the system
message. Characters added/updated through the new routes and
\`story_memory\` saved through \`PATCH /api/stories/{story_id}\` must therefore
appear in the system message on the next
\`POST /api/stories/{story_id}/messages\` and
\`POST /api/stories/{story_id}/messages/stream\` turn, and deleted characters
must no longer appear.

## 5. In-chat Story Memory & Characters UI

### 5.1 \`app/static/index.html\`

In \`.chat-heading\`, add a toggle button between the title and
"Delete story" (wrap the buttons in a small actions container if helpful):

\`\`\`html
<button class="button button-secondary" id="story-details-button" type="button"
        aria-controls="story-details-panel" aria-expanded="false">Memory &amp; Cast</button>
\`\`\`

Directly after \`.chat-heading\` (before \`#error-banner\`), add the panel,
\`hidden\` by default, inside \`#chat-view\`:

\`\`\`html
<section class="story-details-panel" id="story-details-panel" aria-label="Story memory and characters" hidden>
  <form class="story-memory-form" id="story-memory-form">
    <h3>Story memory &amp; setup</h3>
    <label for="edit-setup-prompt">Story setup</label>
    <textarea id="edit-setup-prompt" name="setup_prompt" rows="3"></textarea>
    <label for="edit-story-memory">Story memory</label>
    <textarea id="edit-story-memory" name="story_memory" rows="4"
              placeholder="Pinned facts, scene notes, ongoing state..."></textarea>
    <label for="edit-visual-style">Visual style</label>
    <select id="edit-visual-style" name="visual_style">
      <option value="photorealistic">Photorealistic</option>
      <option value="anime">Anime</option>
      <option value="digital-art">Digital art</option>
      <option value="oil-painting">Oil painting</option>
      <option value="watercolor">Watercolor</option>
    </select>
    <div class="form-actions">
      <button class="button button-primary" type="submit">Save memory</button>
      <span class="story-memory-status" id="story-memory-status" aria-live="polite"></span>
    </div>
  </form>

  <section class="characters-section">
    <h3>Characters</h3>
    <ul class="character-list" id="character-list" aria-label="Characters"></ul>
    <form class="character-form" id="character-form">
      <label for="character-name-input">Name</label>
      <input id="character-name-input" name="name" type="text" maxlength="200" required>
      <label for="character-description-input">Description</label>
      <textarea id="character-description-input" name="notes" rows="2"></textarea>
      <label for="character-appearance-input">Appearance</label>
      <textarea id="character-appearance-input" name="appearance" rows="2"></textarea>
      <div class="form-actions">
        <button class="button button-primary" id="save-character-button" type="submit">Add character</button>
        <button class="button button-secondary" id="cancel-character-button" type="button" hidden>Cancel</button>
      </div>
    </form>
  </section>
</section>
\`\`\`

The visual style options must be the same five values as the New Story
form.

### 5.2 \`app/static/app.js\`

Keep the existing conventions: \`"use strict"\`, IIFE, \`elements\`/\`state\`
objects, the shared \`request()\` helper (shows errors in \`#error-banner\`),
and \`textContent\` for all user/story text (never \`innerHTML\`).

- \`state.characters = []\`.
- \`openStory(storyId)\`: also set \`state.characters = data.characters || []\`,
  hide \`#story-details-panel\`, reset the character form to "add" mode, and
  clear \`#story-memory-status\`.
- \`deleteStory()\`: clear \`state.characters\`.
- \`#story-details-button\` click: toggle \`#story-details-panel.hidden\` and
  \`aria-expanded\`. When opening, fill the memory form from \`state.story\`
  (\`setup_prompt\`, \`story_memory\`, \`visual_style\`) and render the
  character list from \`state.characters\`.
- \`#story-memory-form\` submit: \`preventDefault\`, then
  \`PATCH /api/stories/{state.story.id}\` with JSON
  \`{"setup_prompt": ..., "story_memory": ..., "visual_style": ...}\`. On
  success set \`state.story = data.story\`, refresh the story list, and show
  \`"Saved"\` in \`#story-memory-status\` (it may clear after a few seconds).
- Character list rendering: clear \`#character-list\`; if empty show a
  "No characters yet." item; otherwise for each character in
  \`state.characters\` create an \`<li>\` showing \`name\`, \`appearance\`, and
  \`notes\` (skip blank ones), plus **Edit** and **Delete** buttons.
- \`refreshCharacters()\`: \`GET /api/stories/{state.story.id}/characters\`,
  set \`state.characters = data.characters\`, re-render.
- Delete: \`confirm("Delete this character?")\`; if confirmed,
  \`DELETE /api/stories/{state.story.id}/characters/{character.id}\`, then
  \`refreshCharacters()\`. If the deleted character was being edited, reset
  the form.
- Edit: remember the editing character id, fill \`#character-name-input\`,
  \`#character-description-input\` (\`notes\`), and
  \`#character-appearance-input\` (\`appearance\`), change the save button
  text to "Save character", and show the Cancel button.
- Cancel: clear the form and return to "add" mode.
- \`#character-form\` submit: \`preventDefault\`; if the name is blank do
  nothing. Body \`{"name": ..., "notes": ..., "appearance": ...}\`. If
  editing, \`PATCH /api/stories/{state.story.id}/characters/{editingId}\`;
  otherwise \`POST /api/stories/{state.story.id}/characters\`. Then reset the
  form to "add" mode and \`refreshCharacters()\`.
- Do not send a request when no story is open.

### 5.3 \`app/static/styles.css\`

Dark, mobile-first styling consistent with the existing page: panel with a
border and padding, stacked labels/inputs full width, character items as
cards with small Edit/Delete buttons, touch targets at least 44px tall,
and the panel scrollable (\`max-height\` with \`overflow-y: auto\`) so the
composer stays reachable on a phone. No external fonts, CDNs, or URLs.

## 6. Tests

\`tests/test_character_memory_ui.py\` (offline, stdlib \`unittest\`, temp SQLite
DB, fake Ollama client). Expected on this branch before implementation:
all 249 existing tests pass and the new tests fail. After implementation
all tests pass.

## 7. Done when

- All tests pass.
- On the phone, **Memory & Cast** opens the panel in the chat, Story Memory
  / setup / visual style save and persist, characters can be added, edited,
  and deleted, and the next reply reflects the saved memory and cast.
\`
