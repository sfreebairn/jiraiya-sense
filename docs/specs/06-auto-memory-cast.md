# Spec 06: One-Tap "Auto-update Memory & Cast" From Story

Issue: #14 Add one-tap 'Auto-update Memory & Cast' from story
Milestone 2: Narrative Roleplay Engine

## 1. Goal

Story Memory and the character list are manual right now. This iteration
adds one tap that asks the **local Ollama model** to read the story so far
and fill in:

- the pinned **Story Memory** (a concise summary of key facts and the
  current scene), and
- the **character profiles** (new characters are added; existing ones get
  updated notes and appearance, keeping their reference image).

Everything stays local on the PC (SQLite + local Ollama); no new
third-party dependencies.

## 2. Scope

1. New route \`POST /api/stories/{story_id}/auto-memory\` in \`app/main.py\`.
2. A new **Auto-update from story** button in the **Memory & Cast** panel
   (\`app/static/index.html\`, \`app/static/styles.css\`, \`app/static/app.js\`).

Out of scope: "Surprise me" (#11), image generation (Milestone 3),
changing \`app/storage/\`, changing \`app/llm/\`.

Do **not** change anything in \`tests/\` or \`app/storage/\` and do not add
new dependencies. All **286 existing tests must stay green**; the new
tests live in \`tests/test_auto_memory_cast.py\`.

## 3. Existing building blocks (do not change)

- \`app.state.ollama_client.chat(model=..., messages=..., options=...) -> str\`
  raises \`OllamaConnectionError\` (subclass of \`OllamaError\`) when Ollama
  cannot be reached and \`OllamaError\` for other Ollama failures.
- \`store.get_story(story_id)\`, \`store.list_messages(story_id)\`,
  \`store.list_characters(story_id)\` raise \`StoryNotFoundError\` for a
  missing story.
- \`store.update_story(story_id, *, story_memory=...)\` updates only the
  fields passed as non-\`None\`.
- \`store.update_character(character_id, *, notes=..., appearance=...)\`
  updates \`notes\`/\`appearance\` only when not \`None\`; \`reference_image_path\`
  changes only when passed explicitly, so omitting it keeps the stored
  value (including \`None\`).
- \`store.add_character(story_id, name, appearance="", notes="", ...)\`.
- Story JSON is produced by the existing \`_story_json(story)\` helper
  (exposes \`style\` as \`visual_style\`).
- Model precedence used by the story message routes:
  request \`model\` -> \`story.model\` -> \`settings.ollama_model\` (each
  trimmed; blank counts as missing).

## 4. API: \`POST /api/stories/{story_id}/auto-memory\`

### 4.1 Request body

Optional JSON body:

\`\`\`json
{"model": "optional-model-name", "options": {"temperature": 0.2}}
\`\`\`

- No body at all, an empty body, or \`{}\` are all valid.
- \`model\` (optional string) and \`options\` (optional object) are passed on
  as described below.
- Suggested signature: a Pydantic model \`AutoMemoryRequest\` with
  \`model: str | None = None\` and \`options: dict | None = None\`, used as
  \`request: AutoMemoryRequest | None = None\`. When \`request\` is \`None\`,
  behave as if \`{}\` was sent.

### 4.2 Validation (in this order)

1. **Missing story** -> \`404\` (detail from \`StoryNotFoundError\`, e.g.
   \`"Story 999 not found"\`).
2. **Story has no messages** (\`store.list_messages(story_id)\` is empty)
   -> \`400\` with detail \`"Cannot auto-update memory for a story with no messages."\`.
3. **Model resolution**: \`used_model = request_model or story_model or settings_model\`
   where each candidate is \`.strip()\`ed and blank is treated as missing.
   If none resolve -> \`400\` (detail like the existing
   \`"No model specified. Set a model for the story or OLLAMA_MODEL."\`).

Ollama must not be called when validation fails.

### 4.3 Extraction prompt

Call \`app.state.ollama_client.chat(model=used_model, messages=..., options=request.options)\`
(non-streaming). \`messages\` is a list of \`{"role", "content"}\` dicts. The
combined text of those messages must contain:

- the story's \`setup_prompt\` (when non-blank),
- the story's existing \`story_memory\` (when non-blank),
- each existing character's \`name\`, \`notes\`, and \`appearance\` (when non-blank),
- every conversation message's \`content\`, labeled by role (e.g.
  \`user: ...\` / \`assistant: ...\`), in order.

and must instruct the model to return **ONLY** a JSON object of this shape:

\`\`\`json
{
  "story_memory": "concise updated pinned summary of key facts and current scene",
  "characters": [
    {"name": "Character Name", "notes": "role, personality, relationship", "appearance": "physical description"}
  ]
}
\`\`\`

Recommended layout (any layout satisfying the above is fine):

- a \`system\` message with the task instructions and the JSON shape, plus
  the setup, existing story memory, and existing characters;
- one \`user\` message containing the conversation transcript followed by a
  reminder to reply with only the JSON object.

The prompt should ask the model to keep existing character names exactly
as they are (so they can be matched) and to keep facts already pinned.

### 4.4 Tolerant JSON parsing

Write a helper (e.g. \`_parse_json_object(text) -> dict | None\`) that
accepts:

1. raw JSON: \`{"story_memory": "...", "characters": [...]}\`
2. a markdown-fenced block, e.g.
   \`\`\`json
   { ... }
   \`\`\`
   (with or without the \`json\` language tag, with surrounding prose allowed)
3. a JSON object embedded in surrounding prose, by taking the substring
   from the first \`{\` to the last \`}\` and parsing that.

The parsed value must be a JSON **object** (\`dict\`). A JSON array, string,
number, etc. counts as a parse failure.

### 4.5 Errors from the model (database must stay untouched)

- Reply is blank/whitespace, or cannot be parsed as a JSON object -> \`502\`
  (e.g. detail \`"The model did not return valid JSON for memory."\`).
- \`OllamaConnectionError\` -> \`503\`, detail \`str(exc)\`.
- Other \`OllamaError\` -> \`502\`, detail \`str(exc)\`.

In all of these cases do not write anything: \`story_memory\` and the
characters stay exactly as they were. Catch \`OllamaConnectionError\`
**before** \`OllamaError\`.

### 4.6 Persistence on valid JSON

Given the parsed object \`data\`:

1. **Story memory**: if \`data.get("story_memory")\` is a \`str\` and
   \`data["story_memory"].strip()\` is non-empty, call
   \`store.update_story(story_id, story_memory=data["story_memory"].strip())\`.
   Otherwise leave the existing \`story_memory\` unchanged (blank, missing,
   or non-string values never erase it).
2. **Characters**: if \`data.get("characters")\` is a \`list\`, load the
   story's existing characters once, then for each item:
   - skip the item unless it is a \`dict\` whose \`"name"\` is a \`str\` that is
     non-empty after \`.strip()\`;
   - \`name = item["name"].strip()\`;
   - find an existing character where
     \`existing.name.strip().casefold() == name.casefold()\`;
   - **matched**: build updates only for provided string fields:
     \`notes=item["notes"]\` if \`"notes"\` is present and is a \`str\`, and
     \`appearance=item["appearance"]\` if \`"appearance"\` is present and is a
     \`str\`. If there is at least one update, call
     \`store.update_character(existing.id, **updates)\`. **Never** pass
     \`reference_image_path\` and never rename the character, so the stored
     \`reference_image_path\` and \`name\` are preserved. Do not create a
     duplicate.
   - **not matched**: call
     \`store.add_character(story_id, name=name, notes=<notes if str else "">, appearance=<appearance if str else "">)\`
     and remember the new character so a later item with the same name
     (case-insensitive) updates it instead of creating another duplicate.
   - Existing characters that the model does not mention are left as they
     are (nothing is deleted).

### 4.7 Response

Reload and return \`200 OK\`:

\`\`\`json
{
  "story": { "...": "story JSON from _story_json" },
  "characters": [ { "...": "character JSON" } ],
  "model": "used-model-name"
}
\`\`\`

\`characters\` is \`[asdict(c) for c in store.list_characters(story_id)]\`.

## 5. UI

### 5.1 \`app/static/index.html\`

Inside \`#story-details-panel\` add a button:

\`\`\`html
<button class="button button-secondary" id="auto-memory-button" type="button">Auto-update from story</button>
\`\`\`

A good place is near the top of the panel or next to the **Save memory**
button / \`#story-memory-status\`. Keep every existing id and element.

### 5.2 \`app/static/styles.css\`

Optional small styling so the button fits the panel on a phone. Keep
existing styles.

### 5.3 \`app/static/app.js\`

- Look up \`document.getElementById("auto-memory-button")\` and add a
  \`click\` listener.
- On click, if no \`state.story\` is open, return. Otherwise:
  1. disable the button and set its text to a loading label such as
     \`"Updating..."\`;
  2. \`POST /api/stories/\${state.story.id}/auto-memory\` with
     \`headers: { "Content-Type": "application/json" }\` and body
     \`JSON.stringify({})\` (optionally include \`model\` from the story);
  3. on success: set \`state.story = data.story\`,
     \`state.characters = data.characters\`, set
     \`#edit-story-memory\` value to \`data.story.story_memory || ""\`, call
     \`renderCharacters()\` (updates \`#character-list\`), call
     \`refreshStories()\`, and set \`#story-memory-status\` text to
     \`"Updated from story"\`;
  4. on failure: the existing \`request()\` helper already shows the error
     in \`#error-banner\`; just return;
  5. always (in \`finally\`) re-enable the button and restore its text to
     \`"Auto-update from story"\`.
- Use \`textContent\` / DOM APIs only; never \`innerHTML\`.
- No external scripts or libraries.

## 6. Tests

\`tests/test_auto_memory_cast.py\` (stdlib \`unittest\`, offline, temp SQLite
DB, fake Ollama client) covers:

- \`404\` missing story; \`400\` story with no messages; \`400\` no model.
- \`200\` raw JSON reply: updates \`story_memory\`, adds new characters,
  returns \`{story, characters, model}\`, persisted in SQLite.
- \`200\` markdown-fenced reply; JSON embedded in prose.
- Case-insensitive upsert preserving \`reference_image_path\`, no duplicate,
  blank-name / non-dict entries skipped, blank \`story_memory\` keeps the old
  one, unmentioned characters kept.
- Model precedence and omitted / \`{}\` body.
- Prompt contents sent to \`chat\`.
- \`502\` invalid JSON, \`502\` blank reply, \`502\` \`OllamaError\`,
  \`503\` \`OllamaConnectionError\`, all leaving SQLite untouched.
- UI: \`#auto-memory-button\` in \`#story-details-panel\`; \`app.js\` calls
  \`/auto-memory\` and updates \`#story-memory-status\`.

## 7. Manual check (Windows PC)

\`\`\`cmd
cd C:\\Users\\Daddy\\jiraiya-sense
git checkout feat/auto-memory-cast
git pull origin feat/auto-memory-cast
.venv\\Scripts\\python.exe -m app.main
\`\`\`

Open a story with some chat on the phone, tap **Memory & Cast**, then
**Auto-update from story**. After a short wait the Story memory box and
Characters list should fill in, with status "Updated from story".
