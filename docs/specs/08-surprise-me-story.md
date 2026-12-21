# Spec 08: One-Tap "Surprise Me" Story Creation (Two Versions)

Issue: #11 Add one-tap 'Surprise me' story creation
Milestone 2: Narrative Roleplay Engine (final item)

## 1. Goal

Create a brand-new, playable story with the **local Ollama model** in one
tap. There are **two versions**:

1. **True no-prompts surprise.** One tap on **"Surprise me"** in the
   Stories header. No concept or prompt is sent. The model invents
   everything from scratch: genre, setting, title, setup, Story Memory,
   cast, visual style, and the narrator's opening scene.
2. **Genre or concept surprise.** In the **New story** form, Sean types a
   short genre or concept (for example "cyberpunk train heist") and taps
   **"Generate from concept"**. The model builds the full story, cast,
   memory, and opening scene around that concept.

In both cases the generated story is saved to SQLite with its starting
characters and the opening scene as the first assistant message, then
opened straight into the chat view so Sean can reply immediately.

Everything stays local on the PC (SQLite + local Ollama). No new
third-party dependencies.

**Universal narrator rule (all stories).** Sean: *"In all stories there is a
character that is me. I don't want the AI to think, speak, or act for my
insert character. That is regardless of how the story starts."* So every
story chat turn, and every Surprise me opening scene, must follow the
narrator rule in section 4.7.

## 2. Scope

1. New route \`POST /api/stories/surprise\` in \`app/main.py\`, with a new
   optional-body request model \`SurpriseStoryRequest\`.
2. Frontend changes in \`app/static/index.html\`, \`app/static/app.js\`, and
   \`app/static/styles.css\`:
   - \`#surprise-story-button\` ("Surprise me") in the Stories header, next
     to **"New story"**.
   - A compact **"Surprise from a genre or concept"** block at the top of
     \`#new-story-form\` with \`#surprise-concept-input\` and
     \`#surprise-concept-button\`.

Out of scope: image generation (Milestone 3), refactoring \`app/main.py\`,
changing \`app/storage/\` or \`app/llm/\`.

Do **not** change anything in \`tests/\`, \`app/storage/\`, or \`app/llm/\`, and
do not add new dependencies. All **395 existing tests must stay green**;
the new tests live in \`tests/test_surprise_me_story.py\`.

## 3. Existing building blocks (do not change)

- \`app.state.ollama_client.chat(model=..., messages=..., options=..., format=...)\`
  returns the reply text. \`format="json"\` makes Ollama constrain the model
  to valid JSON.
- \`app.state.ollama_client.list_models() -> list[str]\` returns the
  installed Ollama model names.
- Both raise \`OllamaConnectionError\` (a subclass of \`OllamaError\`) when
  Ollama cannot be reached, and \`OllamaError\` for other Ollama failures.
- \`store.create_story(title, setup_prompt="", story_memory="", style="photorealistic", model="")\`
- \`store.add_character(story_id, name, appearance="", notes="", ...)\`
- \`store.append_message(story_id, role, content)\` (\`role\` may be \`"assistant"\`)
- \`store.list_stories()\`, \`store.list_characters(story_id)\`, \`store.list_messages(story_id)\`
- \`_story_json(story)\` serializes a story (exposes \`style\` as \`visual_style\`).
- \`_parse_json_object(text)\` parses a JSON object from raw text, a
  markdown-fenced block, or JSON embedded in prose (used by auto-memory).
- The five visual styles used by the UI: \`photorealistic\`, \`anime\`,
  \`digital-art\`, \`oil-painting\`, \`watercolor\`.

## 4. API: \`POST /api/stories/surprise\`

### 4.1 Request body

Optional JSON body. No body at all, an empty body, and \`{}\` are all valid.

\`\`\`json
{
  "concept": "cyberpunk train heist",
  "model": "optional-model-name",
  "visual_style": "anime",
  "options": {"temperature": 0.9}
}
\`\`\`

Suggested model:

\`\`\`python
class SurpriseStoryRequest(BaseModel):
    concept: str | None = None
    model: str | None = None
    visual_style: str | None = None
    options: dict | None = None
\`\`\`

Use it as \`request: SurpriseStoryRequest | None = None\`; when \`request\` is
\`None\`, behave as if \`{}\` was sent.

- \`concept\`: optional genre or concept.
  - **Non-empty after \`.strip()\`** -> **concept surprise**: the trimmed
    concept is included verbatim in the Ollama prompt, and the model builds
    the title, setup, memory, cast, and opening scene around it.
  - **Omitted, \`null\`, empty, or whitespace-only** -> **true surprise**:
    the prompt tells the model to invent its own genre and premise from
    scratch.
- \`model\`: optional model name (see 4.2).
- \`visual_style\`: optional. If it is one of the five allowed styles
  (trimmed, case-insensitive), the created story uses it, overriding
  whatever style the model picked. If it is omitted, blank, or not one of
  the five, ignore it and use the model's style (see 4.4).
- \`options\`: optional dict passed straight to \`chat(options=...)\`.

### 4.2 Model resolution

\`\`\`
used_model = request.model  (stripped)
          or settings.ollama_model  (stripped)
          or first installed model from app.state.ollama_client.list_models()
\`\`\`

Blank strings count as missing. If nothing resolves (no request model, no
settings model, and \`list_models()\` returns an empty list) -> \`400\` with a
clear detail such as \`"No model specified. Set 'model' in the request or OLLAMA_MODEL."\`.
If \`list_models()\` is needed and raises \`OllamaConnectionError\` -> \`503\`;
other \`OllamaError\` -> \`502\`. No story is created in these cases.

(Only call \`list_models()\` when neither the request nor settings provides a
model.)

### 4.3 Ollama call and prompt

Call
\`app.state.ollama_client.chat(model=used_model, messages=..., options=request.options, format="json")\`
(non-streaming). \`messages\` is a list of \`{"role", "content"}\` dicts.

The combined text of the messages must:

- ask for **ONLY a single JSON object** with these keys:
  - \`"title"\`: a short, non-empty story title (string),
  - \`"setup_prompt"\`: the story setup / narrator instructions (string),
  - \`"story_memory"\`: a concise starting Story Memory (string),
  - \`"visual_style"\`: one of \`photorealistic\`, \`anime\`, \`digital-art\`,
    \`oil-painting\`, \`watercolor\` (list these five in the prompt),
  - \`"characters"\`: an array of \`{"name", "notes", "appearance"}\` objects
    for the starting cast (may be empty),
  - \`"opening_message"\`: the narrator's opening scene that starts the story
    (non-empty string).
- **Concept mode:** contain the trimmed concept text exactly, and tell the
  model to build the story around that genre/concept.
- **True surprise mode:** not depend on any user concept; tell the model to
  invent an original genre, setting, and premise itself.
- **Narrator rule for the opening scene:** say that the story has a player
  insert character who represents the user, and that `opening_message`
  must set the scene and introduce the other characters and hooks
  **without** thinking, speaking, feeling, deciding, or acting for the
  user's character, leaving room for the user's first move (see 4.7).

### 4.4 Parsing and validation of the reply

1. Parse the reply with \`_parse_json_object(reply)\` (tolerates fenced JSON
   and JSON embedded in prose, same as auto-memory).
2. If the reply is not a JSON object, or \`title\` is missing / not a string /
   blank after \`.strip()\`, or \`opening_message\` is missing / not a string /
   blank after \`.strip()\` -> \`502\` with a clear detail (for example
   \`"The model did not return a usable story. Try Surprise me again."\`).
3. \`setup_prompt\` and \`story_memory\`: use the stripped string if present
   and a string; otherwise \`""\`.
4. \`visual_style\`:
   - if the request gave a valid style (4.1), use it;
   - else if the model's \`visual_style\` is one of the five (trimmed,
     case-insensitive), use its canonical lowercase value;
   - else \`"photorealistic"\`.
5. \`characters\`: if it is a list, for each entry that is a dict with a
   string \`name\` that is non-blank after \`.strip()\`, add a character with
   the trimmed name, \`notes\` (string or \`""\`), and \`appearance\` (string or
   \`""\`), trimmed. Skip everything else (non-dicts, blank or missing names).
   Missing or non-list \`characters\` means no characters. Duplicate names are
   allowed to be stored as-is; no special handling required.

### 4.5 Ollama errors

- \`chat\` raises \`OllamaConnectionError\` -> \`503\` with the error text.
- \`chat\` raises another \`OllamaError\` -> \`502\` with the error text.

**No orphan stories:** on any error (\`400\`, \`502\`, \`503\`), nothing is
written to SQLite: no story, no characters, no messages. Parse and validate
the whole reply **before** creating the story.

### 4.6 Success

1. Create the story:
   \`store.create_story(title, setup_prompt=..., story_memory=..., style=<resolved visual_style>, model=used_model)\`.
2. Add the generated starting characters (4.4 step 5), in order.
3. Save the stripped \`opening_message\` as the first message of the story
   with role \`"assistant"\`.
4. Return HTTP **\`201\`**:

\`\`\`json
{
  "story": { "id": 1, "title": "...", "setup_prompt": "...", "story_memory": "...", "visual_style": "...", "model": "...", "...": "..." },
  "characters": [ { "id": 1, "story_id": 1, "name": "...", "notes": "...", "appearance": "...", "...": "..." } ],
  "opening_message": { "id": 1, "story_id": 1, "role": "assistant", "content": "...", "...": "..." }
}
\`\`\`

- \`story\` uses \`_story_json\`.
- \`characters\` is the list from \`store.list_characters(story.id)\` (as dicts,
  same shape as \`GET /api/stories/{id}\`); \`[]\` when there are none.
- \`opening_message\` is the saved message as a dict (\`dataclasses.asdict\`),
  same shape as messages in \`GET /api/stories/{id}\`.

The new story must then work with the existing routes: \`GET /api/stories/{id}\`
returns the opening message in \`messages\`, and sending the next chat message
continues from it.

### 4.7 Universal narrator rule (player insert character)

Applies to **all** stories, however they were created (manual **New story**
or either Surprise me version).

Add one module-level constant in `app/main.py`, for example
`NARRATOR_RULE`, a short paragraph that says:

- There is a player / insert character in the story who represents the user.
- **Never** think, speak, feel, decide, or act on behalf of the user's
  character.
- Only narrate the world, the environment, and the other characters (NPCs),
  and stop to let the user decide their own character's thoughts, words,
  and actions.

**Story chat (`build_story_messages`, used by both
`POST /api/stories/{id}/messages` and `POST /api/stories/{id}/messages/stream`):**

- The narrator rule is **always** part of the system prompt, even when
  `setup_prompt`, `story_memory`, characters, and style are all empty (in
  that case the request now starts with a `system` message containing the
  rule, instead of only the user message).
- Put the rule as the **last** section of the single existing system
  message, after `Visual style: ...`, separated by a blank line, so the
  existing sections keep their current order. If there are no other
  sections, the system message content is just the rule.
- Keep exactly one `system` message at the start, as today.

**Surprise me (`POST /api/stories/surprise`):** include the same rule (or
the same wording) in the generation prompt, applied to `opening_message`.

#### Conflict with existing exact-match tests (needs Sean's OK)

These existing tests compare the messages sent to Ollama **exactly**, so
adding the narrator rule to story chat will make them fail unless they are
updated:

- `tests/test_mobile_chat_ui.py`
  - `test_first_turn_without_context_sends_only_user_message` (expects no
    system message when style is empty)
  - `test_default_visual_style_is_included_as_system_message`
  - `test_system_message_combines_setup_memory_characters_and_style`
  - `test_system_message_with_only_story_memory`
  - `test_history_includes_prior_messages_in_order`
- `tests/test_streaming_chat.py`
  - `test_first_turn_without_context_sends_only_user_message`
  - `test_system_message_combines_setup_memory_characters_and_style`
  - `test_history_includes_prior_messages_in_order`
- `tests/test_character_memory_ui.py`
  - `test_characters_added_via_api_appear_in_chat_system_message`
  - `test_updated_character_and_story_memory_appear_in_stream_system_message`

Until Sean approves, **do not edit those tests**. If approved, the minimal
change is to append a blank line plus the narrator rule to each expected
system content (and, for the two "without context" tests, expect a leading
system message containing the rule). The new tests in
`tests/test_surprise_me_story.py` check the rule with substring checks, so
they do not depend on its exact wording.

## 5. Frontend

### 5.1 HTML (\`app/static/index.html\`)

1. In \`.sidebar-heading\`, next to \`#new-story-button\`, add:

   \`\`\`html
   <button class="button button-secondary surprise-button" id="surprise-story-button" type="button">Surprise me</button>
   \`\`\`

   Suggested order inside the heading: \`<h2>Stories</h2>\`, then a small
   wrapper (for example \`<div class="sidebar-actions">\`) holding
   **Surprise me** and **New story**, so they sit side by side and wrap
   cleanly on narrow screens. A wrapper is optional.

2. At the **top** of \`#new-story-form\` (before the manual Title field), add
   a compact block:

   \`\`\`html
   <section class="surprise-concept" id="surprise-concept-section" aria-label="Surprise from a genre or concept">
     <h4>Surprise from a genre or concept</h4>
     <label for="surprise-concept-input">Genre or concept (optional)</label>
     <input id="surprise-concept-input" type="text" maxlength="200"
            placeholder="e.g. cyberpunk train heist, cozy tavern fantasy, noir mystery">
     <button class="button button-secondary" id="surprise-concept-button" type="button">Generate from concept</button>
   </section>
   \`\`\`

   The exact label text may vary, but the ids, the \`type="button"\` on both
   buttons, and a placeholder mentioning example genres/concepts are
   required. \`#surprise-concept-input\` must **not** be \`required\` and must
   not have \`name="title"\` (it must not interfere with the manual form).

### 5.2 JavaScript (\`app/static/app.js\`)

- Clicking \`#surprise-story-button\` starts a **true surprise**:
  \`POST /api/stories/surprise\` with a JSON body that has **no** \`concept\`
  (or \`concept\` omitted), plus \`model: state.preferredModel\` when
  \`state.preferredModel\` is set.
- Clicking \`#surprise-concept-button\` starts a **concept surprise**:
  \`POST /api/stories/surprise\` with a JSON body containing:
  - \`concept\`: the trimmed \`#surprise-concept-input\` value **only when it
    is non-empty** (if blank, omit it, so the request behaves as a true
    surprise; forgiving, no error),
  - \`visual_style\`: the value of \`#visual-style-select\` **only if the user
    changed it** from its default in this form session; otherwise omit it so
    the model picks a fitting style,
  - \`model: state.preferredModel\` when set.
  Pressing Enter inside \`#surprise-concept-input\` must not submit the
  manual New story form in a confusing way; simplest is fine.
- While any surprise request is in flight:
  - disable **both** \`#surprise-story-button\` and \`#surprise-concept-button\`,
  - change the clicked button's text to \`"Dreaming..."\` (or \`"Creating..."\`).
- On success (\`201\`): \`refreshStories()\`, then \`openStory(data.story.id)\`
  so the new story opens directly in the chat view with its opening scene;
  hide \`#new-story-form\`, clear \`#surprise-concept-input\`, and reset the
  manual form fields.
- On failure: show the error in \`#error-banner\` (the shared \`request()\`
  helper already does this) and **keep the current view** (do not clear the
  open story, do not close the form, do not clear the concept input).
- In \`finally\`: re-enable both surprise buttons and restore their original
  labels (\`"Surprise me"\`, \`"Generate from concept"\`).
- Keep **zero \`innerHTML\`** usage in \`app.js\`.

### 5.3 CSS (\`app/static/styles.css\`)

- Both surprise buttons are at least 44px tall touch targets (the shared
  \`.button\` rule already gives \`min-height: 44px\`; don't override it lower).
- \`#surprise-story-button\` uses secondary/accent styling so it reads as an
  alternative to the primary **New story** button (for example
  \`.button-secondary\` plus an accent border/colour).
- The Stories heading actions wrap cleanly on narrow phone screens
  (\`flex-wrap: wrap\` on the heading or actions wrapper).
- The concept block is compact and visually separated from the manual
  fields (for example a border or background), and stacks nicely on phones.

## 6. Acceptance

- All 395 existing tests pass, plus all tests in
  \`tests/test_surprise_me_story.py\`.
- On the phone: tapping **Surprise me** opens a new playable story with an
  opening scene; opening **New story**, typing a concept, and tapping
  **Generate from concept** opens a new story built around that concept.
- When Ollama is down or returns junk, a clear error shows in the banner
  and no empty story appears in the list.
- Every story chat turn (streaming and non-streaming) and every Surprise me
  generation prompt carries the narrator rule from 4.7.
