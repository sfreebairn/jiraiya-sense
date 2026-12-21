# Spec 07: Mobile UI Polish (Keyboard, Starting Characters, Model Picker, Labels, Pinned Memory & Cast)

Issue: #16 Polish mobile UI: keyboard focus, initial characters, single-model picker
Milestone 2: Narrative Roleplay Engine

## 1. Goal

Five real-device mobile UX fixes caught while testing on Sean's phone:

1. **Hide the Model picker when only one model is installed.**
2. **Add starting characters while creating a story.**
3. **Clearer character field labels** ("Personality & role",
   "Appearance (for photos)").
4. **Mobile keyboard covering the message box on the first tap.**
5. **Reveal-on-scroll-up chat header and Memory & Cast access**: the
   Memory & Cast bar hides while scrolling down / reading and comes back
   quickly when scrolling up, so it is reachable without scrolling back to
   the top of the conversation ("I have to scroll up to the top of the
   conversation to access the memory functions.").

Everything stays local on the PC (SQLite + local Ollama); no new
third-party dependencies, and no external scripts, fonts, or CDNs.

## 2. Scope

- \`app/main.py\`: \`POST /api/stories\` accepts optional starting characters.
- \`app/static/index.html\`, \`app/static/styles.css\`, \`app/static/app.js\`:
  UI changes for all five requirements.

Out of scope: changing \`app/storage/\` (the existing
\`store.add_character\` / \`store.list_characters\` are enough), changing
\`app/llm/\`, "Surprise me" (#11), image generation (Milestone 3).

Do **not** change anything in \`tests/\` and do not add new dependencies.
All **330 existing tests must stay green**; the new tests live in
\`tests/test_mobile_ui_polish.py\`.

Important existing constraint: \`tests/test_mobile_chat_ui.py\` asserts
that the \`POST /api/stories\` response has **exactly** the key
\`{"story"}\` (\`set(data) == {"story"}\`). Therefore the create-story
response must **not** gain a \`characters\` key. Starting characters are
verified with \`GET /api/stories/{story_id}/characters\` (and
\`GET /api/stories/{story_id}\`, which already returns \`characters\`).

## 3. Requirement 1: hide the Model picker for a single model

### 3.1 \`app/static/index.html\`

Wrap the existing Model label and \`#model-select\` in one wrapper with
\`id="model-selector-group"\`:

\`\`\`html
<div class="model-selector-group" id="model-selector-group">
  <label for="model-select">Model</label>
  <select id="model-select" name="model">
    <option value="">Default model</option>
  </select>
</div>
\`\`\`

Keep \`#model-select\` and its options exactly as they are. The wrapper is
visible by default (no \`hidden\` attribute), so if \`/api/models\` fails the
picker is still shown.

### 3.2 \`app/static/app.js\`

In \`loadModels()\`, after the model list is loaded successfully:

- \`data.models.length >= 2\`: show the wrapper
  (\`elements.modelSelectorGroup.hidden = false\`).
- \`data.models.length <= 1\` (exactly one or zero models): hide the wrapper
  (\`elements.modelSelectorGroup.hidden = true\`).
- In every case keep the existing auto-selection logic unchanged: fill
  \`#model-select\` options, compute \`state.preferredModel\`, and set
  \`elements.modelSelect.value = state.preferredModel\`, so a single
  installed model is still sent as \`model\` when creating a story.
- If \`/api/models\` fails (the existing \`catch\` block), do not hide the
  wrapper.

Add \`modelSelectorGroup: document.getElementById("model-selector-group")\`
to \`elements\`. Guard against a missing element if you like
(\`if (elements.modelSelectorGroup)\`).

### 3.3 \`app/static/styles.css\`

\`.new-story-form\` is a grid; a plain wrapper \`div\` becomes one grid cell,
so make the wrapper stack its label and select like the form does, e.g.

\`\`\`css
.model-selector-group {
  display: grid;
  gap: 0.55rem;
}
\`\`\`

The global \`[hidden] { display: none !important; }\` rule already hides it.

## 4. Requirement 2: starting characters during story creation

### 4.1 Backend: \`POST /api/stories\`

Add an optional \`characters\` field to \`CreateStoryRequest\`:

\`\`\`python
class InitialCharacter(BaseModel):
    name: str
    notes: str | None = None
    appearance: str | None = None


class CreateStoryRequest(BaseModel):
    ...existing fields unchanged...
    characters: list[InitialCharacter] | None = None
\`\`\`

Request example:

\`\`\`json
{
  "title": "Raven's Hollow",
  "setup_prompt": "A stormy night at the inn.",
  "characters": [
    {"name": "Eldric", "notes": "Innkeeper, wary of strangers", "appearance": "Grey beard, leather apron"},
    {"name": "Mara"}
  ]
}
\`\`\`

Rules:

1. \`characters\` omitted, \`null\`, or \`[]\` -> behaves exactly as today; the
   story is created with no characters.
2. Type errors are rejected by request validation with \`422\` **before**
   any story is created: \`characters\` not a list, an item that is not an
   object, a missing \`name\`, or a non-string \`name\` / \`notes\` /
   \`appearance\`. No story row is left behind.
3. Blank title keeps the existing \`400\` and creates nothing, even when
   \`characters\` is present.
4. After the story is created, for each item **in order**:
   - \`name = item.name.strip()\`; if \`name\` is empty (blank or
     whitespace-only row) **skip the item** (do not error);
   - \`notes = (item.notes or "").strip()\`;
   - \`appearance = (item.appearance or "").strip()\`;
   - \`store.add_character(story.id, name, appearance=appearance, notes=notes)\`.
5. Response: \`201\` with the unchanged body \`{"story": {...}}\`.
6. The created characters are returned by
   \`GET /api/stories/{story_id}/characters\` and by
   \`GET /api/stories/{story_id}\` in creation order, and are included in
   the chat system prompt like characters added any other way.

### 4.2 Frontend: \`app/static/index.html\`

Inside \`#new-story-form\`, after the model selector and before
\`.form-actions\`, add a "Starting characters (optional)" section:

\`\`\`html
<section class="initial-characters" id="initial-characters-section" aria-label="Starting characters (optional)">
  <h4>Starting characters (optional)</h4>
  <div class="initial-character-list" id="initial-characters-list"></div>
  <button class="button button-secondary" id="add-initial-character-button" type="button">+ Add character</button>
</section>
\`\`\`

The list starts empty. Rows are created by \`app.js\`.

### 4.3 Frontend: \`app/static/app.js\`

Each row appended to \`#initial-characters-list\` is an element with class
\`initial-character-row\` containing (built with \`document.createElement\`,
never \`innerHTML\`):

- a **Name** label + text input with class \`initial-character-name\` and
  \`maxlength="200"\`;
- a **Personality & role** label + textarea with class
  \`initial-character-notes\` and a concrete placeholder (see section 5);
- an **Appearance (for photos)** label + textarea with class
  \`initial-character-appearance\` and a concrete placeholder (see
  section 5);
- a **Remove** button (\`type="button"\`, class
  \`initial-character-remove\`) that removes that row.

Labels must be associated with their inputs (\`label.htmlFor = input.id\`
with a unique generated id, or wrap the input in the \`label\`).

Behavior:

- Clicking \`#add-initial-character-button\` appends one empty row (and may
  focus its Name input).
- In \`createStory(event)\`, collect the rows: for each
  \`.initial-character-row\`, read the three inputs, trim them, and **skip
  rows whose Name is blank**. If at least one row remains, set
  \`body.characters = [{name, notes, appearance}, ...]\`; otherwise omit
  \`characters\` (sending \`[]\` is also fine).
- Reset: remove all rows from \`#initial-characters-list\`
  (\`replaceChildren()\`) after a successful create (together with
  \`elements.newStoryForm.reset()\`), and when **New story** opens the form
  and when **Cancel** closes it, so a new story never starts with leftover
  rows.

### 4.4 \`app/static/styles.css\`

Small styling for \`.initial-characters\` and \`.initial-character-row\`
(e.g. a bordered card per row, full-width inputs with \`min-height: 44px\`)
so it works on a phone.

## 5. Requirement 3: clearer character field labels

Across **both** the New Story starting-character rows **and** the in-chat
**Memory & Cast** character form:

| Field (API/DB) | Old label     | New label                  | Placeholder (example)                                         |
| -------------- | ------------- | -------------------------- | ------------------------------------------------------------- |
| \`notes\`        | Description   | **Personality & role**     | \`Who they are, how they act, relationship to the story\`       |
| \`appearance\`   | Appearance    | **Appearance (for photos)**| \`Physical traits: hair, eyes, build, outfit (used for photos)\` |

- In \`app/static/index.html\`, change
  \`<label for="character-description-input">Description</label>\` to
  \`Personality & role\` and
  \`<label for="character-appearance-input">Appearance</label>\` to
  \`Appearance (for photos)\`, and add \`placeholder\` attributes to
  \`#character-description-input\` and \`#character-appearance-input\`.
- The starting-character rows built in \`app.js\` use the same two labels
  and placeholders.
- Placeholders must be non-empty and concrete; the exact wording may
  differ from the examples.
- Keep element ids (\`character-description-input\`,
  \`character-appearance-input\`), \`name="notes"\`, \`name="appearance"\`,
  and all API/DB field names unchanged.

## 6. Requirement 4: mobile keyboard focus fix

### 6.1 \`app/static/index.html\`

Add \`interactive-widget=resizes-content\` to the viewport meta tag:

\`\`\`html
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover, interactive-widget=resizes-content">
\`\`\`

Keep \`width=device-width\` and \`viewport-fit=cover\`.

### 6.2 \`app/static/styles.css\`

- Define a viewport height variable with fallbacks, e.g. in \`:root\`:

  \`\`\`css
  :root {
    --app-height: 100vh;
  }
  \`\`\`

  and use \`height: var(--app-height)\` on the app shell (with
  \`100dvh\` as an additional fallback where useful).
- The composer stays the last flex item of \`.chat-view\`, inside the
  viewport-height shell, so it is always directly above the bottom edge
  (and therefore above the on-screen keyboard once the shell shrinks).

### 6.3 \`app/static/app.js\`

- Add a function (e.g. \`updateAppHeight()\`) that sets
  \`document.documentElement.style.setProperty("--app-height", height + "px")\`
  from \`window.visualViewport.height\` when \`window.visualViewport\`
  exists, otherwise \`window.innerHeight\`.
- Call it once on startup, and listen to \`resize\` **and** \`scroll\` on
  \`window.visualViewport\` (guarded by \`if (window.visualViewport)\`), plus
  \`window\` \`resize\` / \`orientationchange\` as a fallback.
- Add a \`focus\` listener on \`#message-input\` that, after the keyboard has
  started opening (e.g. \`window.setTimeout(..., 300)\` and/or
  \`requestAnimationFrame\`), updates the height and brings the composer
  into view: \`elements.composerForm.scrollIntoView({ block: "end" })\`
  (or \`elements.messageInput.scrollIntoView(...)\`) and scrolls the
  transcript to the bottom
  (\`elements.transcript.scrollTop = elements.transcript.scrollHeight\`).
  This makes the very first tap keep the message box above the keyboard.

## 7. Requirement 5: reveal-on-scroll-up chat header and Memory & Cast access

Problem: on a phone, a long conversation makes the whole page scroll, so
the chat heading with the **Memory & Cast** button scrolls out of view and
Sean has to scroll back to the top of the conversation to open it.

After testing `a5c4dd5` on the phone, Sean clarified what he wants:
**the Memory & Cast bar should hide out of the way while scrolling down /
reading, and come back quickly the instant he starts scrolling up** (like a
mobile browser address bar).

Required layout (`app/static/styles.css`, plus markup only if needed):

1. **Lock the app to the viewport**: `html, body` and `.app-shell` get
   `height: var(--app-height)` (with `100vh` / `100dvh` fallbacks; keep
   `--app-height: 100vh` in `:root` and use
   `@supports (height: 100dvh) { :root { --app-height: 100dvh; } }`) and
   `overflow: hidden`, so the document itself never scrolls.
   `.app-shell` uses `height: var(--app-height); max-height: var(--app-height);`
   and must **not** set `min-height: 100vh` / `min-height: 100dvh`, which
   would override the height and let the page grow.
2. **Flex chain can shrink and clip**: `.app-layout`, `.chat-panel`, and
   `.chat-view` get `min-height: 0` **and** `overflow: hidden`, so scrolling
   is locked to `.chat-transcript`. In `@media (min-width: 800px)`,
   `.chat-panel, .chat-view` must keep `min-height: 0` (not
   `calc(100vh - 72px)`). On phones the stories sidebar may scroll on its own
   (`overflow-y: auto`) and should not push the chat off-screen (e.g.
   `max-height` on `.story-sidebar` for narrow screens).
3. **Only the messages scroll**: `.chat-transcript` keeps
   `flex: 1; overflow-y: auto` and adds `min-height: 0`.
4. **Header that hides on scroll down and reveals on scroll up**:
   `.chat-heading` (which contains `#story-details-button`,
   **Memory & Cast**) stays at the top of the chat: `flex-shrink: 0` (or
   `flex: 0 0 auto`) and `position: sticky; top: 0; z-index: 20;`, with
   `max-height: 140px; overflow: hidden;` and a short transition on
   `max-height`, `padding`, `opacity`, and `border-color`. The collapsed
   state is the class `is-hidden`:

   ```css
   .chat-heading.is-hidden {
     max-height: 0;
     min-height: 0;
     padding-top: 0;
     padding-bottom: 0;
     border-bottom-color: transparent;
     opacity: 0;
     pointer-events: none;
   }
   ```

5. **Memory & Cast panel right under the header**: `#story-details-panel`
   stays between `.chat-heading` and `#chat-transcript` in the DOM (as
   today), with `flex-shrink: 0` and its own `max-height` (already
   `min(52vh, 32rem)`; a `dvh`/`--app-height` based value is fine) and
   `overflow-y: auto`, so a long panel scrolls inside itself instead of
   pushing the chat off-screen.
6. **Pinned composer**: `.composer` stays at the bottom of `.chat-view`
   (`flex-shrink: 0` / `flex: 0 0 auto`; `position: sticky; bottom: 0`
   may stay).

Required behavior (`app/static/app.js`):

- Keep a reference `chatHeading: document.querySelector(".chat-heading")`
  in `elements`.
- Listen to `scroll` on `elements.transcript` with `{ passive: true }` and
  remember `lastTranscriptScrollTop`:
  - `currentTop = Math.max(0, elements.transcript.scrollTop)`,
    `delta = currentTop - lastTranscriptScrollTop`;
  - near the top (`currentTop <= 12`) or while **Memory & Cast** is open
    (`!elements.storyDetailsPanel.hidden`): show the header;
  - scrolling down (`delta > 6` and `currentTop > 48`): add `is-hidden`;
  - scrolling up (`delta < -6`): remove `is-hidden`;
  - then store `lastTranscriptScrollTop = currentTop`.
- A helper such as `setChatHeadingHidden(hidden)` toggles `is-hidden` on
  `.chat-heading` and always keeps it visible while the details panel is
  open.
- Opening or switching stories, and clicking `#story-details-button`,
  shows the header again and resets `lastTranscriptScrollTop`.
- Programmatic scrolls to the bottom (rendering messages, sending,
  streaming, focusing the message box) update `lastTranscriptScrollTop`
  so they are not mistaken for the user scrolling down.

Result: while reading down a long conversation the Memory & Cast bar tucks
away; a small upward flick brings it straight back, and opening
**Memory & Cast** shows the panel directly below the header.

Desktop (`@media (min-width: 800px)`) must keep working: sidebar on the
left, chat on the right.

### 7.1 Follow-up: also hide the top banner and Stories strip on phones

After testing `84fb66d` on the phone, Sean asked for the **Jiraiya Sense**
banner (`.topbar`) and the **Stories** strip (`.story-sidebar`: heading,
**New story** button, story pills) to hide on scroll down as well, because
together they still take up about a third of the screen while reading. They
must come back immediately when he starts scrolling up, together with the
**Memory & Cast** bar.

Required CSS (`app/static/styles.css`), inside a new
`@media (max-width: 799px)` block so desktop (`min-width: 800px`, sidebar on
the left) is unaffected:

- `.topbar` and `.story-sidebar` get a short transition on `max-height`,
  `padding`, `opacity`, and `border-color`. `.topbar` needs a finite
  `max-height` (e.g. `160px`) so it can animate; `.story-sidebar` keeps its
  existing `max-height: 45%` and its own `overflow-y: auto` while visible
  (so the open New Story form can still scroll).
- Collapsed state, driven by the class `chrome-hidden` on `.app-shell`:

  ```css
  .app-shell.chrome-hidden .topbar,
  .app-shell.chrome-hidden .story-sidebar {
    max-height: 0;
    min-height: 0;
    padding-top: 0;
    padding-bottom: 0;
    border-bottom-width: 0;
    opacity: 0;
    overflow: hidden;
    pointer-events: none;
  }
  ```

Required JS (`app/static/app.js`):

- Add `appShell: document.querySelector(".app-shell")` to `elements`.
- `setChatHeadingHidden(hidden)` computes `shouldHide`: keep it visible
  (`shouldHide = false`) while **Memory & Cast** is open
  (`!elements.storyDetailsPanel.hidden`) or while the New Story form is
  open (`!elements.newStoryForm.hidden`). It toggles `is-hidden` on
  `.chat-heading` and `chrome-hidden` on `.app-shell` together, so the
  banner, Stories strip, and Memory & Cast bar hide and reveal in sync.
- Clicking **New story** to open `#new-story-form` calls
  `setChatHeadingHidden(false)` so the top chrome is visible while
  creating a story.

## 8. Tests

\`tests/test_mobile_ui_polish.py\` (stdlib \`unittest\`, offline, temp SQLite
DB, fake Ollama client) covers:

- **Backend**: create without \`characters\` keeps \`{"story"}\` and no
  characters; starting characters saved in order with trimmed fields and
  returned by \`GET .../characters\` and \`GET /api/stories/{id}\`; \`null\`
  notes/appearance become \`""\`; blank-name rows skipped; blank title with
  characters -> \`400\`; malformed \`characters\` -> \`422\` with no story
  created; starting characters feed the chat system prompt.
- **HTML**: \`#model-selector-group\` wraps \`#model-select\`; starting
  characters section, list, and \`#add-initial-character-button\` inside
  \`#new-story-form\`; new labels and placeholders in Memory & Cast;
  \`interactive-widget=resizes-content\` in the viewport meta; heading,
  panel, transcript, composer order.
- **JS**: hides/shows the model group by model count while keeping
  auto-selection; builds starting-character rows with the new labels and a
  Remove button; sends \`characters\` on create; resets rows; uses
  \`visualViewport\` resize/scroll to set \`--app-height\`; focuses
  \`#message-input\` and scrolls the composer into view; no \`innerHTML\`.
- **CSS**: \`--app-height\`, viewport-locked shell with
  \`overflow: hidden\`, \`min-height: 0\` on the flex chain and transcript,
  non-shrinking pinned \`.chat-heading\`, scrollable
  \`.story-details-panel\`, non-shrinking \`.composer\`.

## 9. Manual check (Windows PC)

\`\`\`cmd
cd C:\\Users\\Daddy\\jiraiya-sense
git checkout feat/mobile-ui-polish
git pull origin feat/mobile-ui-polish
.venv\\Scripts\\python.exe -m app.main
\`\`\`

On the phone:

1. With one Ollama model installed, **New story** shows no Model picker.
2. **New story** -> **+ Add character**, fill in a character, create the
   story: **Memory & Cast** lists that character with **Personality &
   role** and **Appearance (for photos)** labels.
3. Open a long conversation and scroll down: the **Memory & Cast** bar
   hides. Flick up slightly: it slides back in right away. At the very top
   of the conversation it is always visible, and it stays visible while
   the **Memory & Cast** panel is open.
4. Tap the message box once: it stays visible above the keyboard.
5. Scroll down in a long conversation: the **Jiraiya Sense** banner and
   the **Stories** strip hide too, leaving the messages almost full screen.
   Flick up slightly: all three come back right away. On a wide desktop
   window the left sidebar stays visible.
