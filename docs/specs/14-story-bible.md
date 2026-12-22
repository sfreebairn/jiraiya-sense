# Spec 14: Story Bible (Three-Act, Kishōtenketsu, Freeform) + Consolidated Generator + Auto-Memory Cast Fix

Tests: `tests/test_story_bible.py`, `tests/test_surprise_me_story.py`, `tests/test_auto_memory_cast.py`

## Design Goals & Constraints
- **Lean context for local 12B models:** Keep Story Bible prompt injection compact and focused on world rules and the current act goal. Do **not** duplicate `characters` or `story_memory` inside the Story Bible prompt block (they are already injected in `build_story_messages`).
- **Mobile-first UI:** Primary use case is a phone browser. **Memory & Cast** becomes a section inside the **Story Bible** drawer (`#story-details-panel`) with responsive tabs/sections so peeking at the current act, editing memory, or managing characters is one tap without excessive scrolling.
- **No new pip dependencies.** All existing character/message JSON contracts remain compatible.

---

## Part A: Story Bible Model & Storage (`app/story_bible.py`, `app/storage/sqlite.py`)

### A1. Data Model
`NarrativeStructure(str, Enum)`:
- `FREEFORM = "freeform"` (default when blank / unset)
- `THREE_ACT = "three_act"` — acts: `setup` (`Setup`), `confrontation` (`Confrontation`), `resolution` (`Resolution`)
- `KISHOTENKETSU = "kishotenketsu"` — acts: `ki` (`Ki`), `sho` (`Sho`), `ten` (`Ten`), `ketsu` (`Ketsu`)

`StoryAct`: `key: str`, `name: str`, `goal: str` (all non-empty strings).
`WorldRule`: `text: str` (non-empty), `hard_constraint: bool = True`.

`StoryBible`:
- `premise: str = ""`
- `structure_mode: NarrativeStructure = NarrativeStructure.FREEFORM`
- `acts: list[StoryAct]` — empty list for `freeform`; populated with defaults (or validated custom acts) for `three_act` and `kishotenketsu`.
- `current_act: str | None` — `None` for `freeform`; defaults to the first act's `key` when structured and must match an act key in `acts`.
- `world_rules: list[WorldRule]` — list of hard/soft world rules.
- `is_empty() -> bool`: True when `structure_mode == FREEFORM`, `premise` is blank, and `world_rules` is empty.
- `to_dict()` / `from_dict()` JSON serialization.

### A2. 1-in-7 Kishōtenketsu Auto-Selection
`choose_auto_structure(rng=None) -> NarrativeStructure`:
- Picks `KISHOTENKETSU` with probability **1/7** (`rng.randrange(7) == 0`) and `THREE_ACT` with probability **6/7**.

### A3. Prompt Rendering (`render_story_bible_prompt`)
- Returns `""` when `bible.is_empty()`.
- Compact DM guidance block:
  - Explicitly preserves player agency (never dictate actions/thoughts/decisions, never railroad; offer natural in-world hooks toward the current act goal).
  - When structured: includes `Structure`, `Current act`, `Current act goal`, and the next act's name/goal as subtle foreshadowing context (without rushing).
  - Includes `Premise` (if non-blank), `Hard world rules` (absolute constraints), and `World details` (soft guidance).
- Injected into `build_story_messages()` in `app/prompts.py` when non-empty.

### A4. SQLite Persistence
- Add `story_bible TEXT NOT NULL DEFAULT ''` column to `stories` (auto-migrated via `_migrate_stories` on existing databases).
- Existing stories (and manually created stories where act structure is left blank) store `""` / freeform blank Story Bible, which can be edited or generated later.
- `Story.story_bible: str = ""` (raw JSON string or `""`).
- `story_json(story)` includes `"story_bible"` as a structured dict (`StoryBible.to_dict()` or blank freeform dict) so the API and UI always work with structured JSON.
- `StoryStore.create_story` and `StoryStore.update_story` accept optional `story_bible`.

---

## Part B: Consolidated Generator (Remove Standalone "Surprise me" Button)

- **Remove `#surprise-story-button`** from the Stories sidebar header in `app/static/index.html` and `app/static/app.js`.
- **`#surprise-concept-button` ("Generate from concept")** inside `#new-story-form` handles **both**:
  - Non-empty `#surprise-concept-input`: generates a story around that concept.
  - Completely blank `#surprise-concept-input`: runs the full "true surprise" invention flow (no concept required).
- Add an optional **Story structure** selector (`#story-structure-select`) in `#new-story-form`:
  - Default `""` (**Freeform / Auto**):
    - On manual **Create story**: blank structure creates a **Freeform** story (no acts). Choosing `three_act` or `kishotenketsu` initializes default acts for that structure.
    - On **Generate from concept**: blank structure uses `choose_auto_structure()` (**1/7 Kishōtenketsu**, **6/7 Three-Act**). Choosing an explicit structure respects the user's choice (`freeform` generates world rules/premise without acts; `three_act`/`kishotenketsu` uses that structure).
- `POST /api/stories/surprise` accepts optional `structure_mode` (`""` / `"auto"` / `"freeform"` / `"three_act"` / `"kishotenketsu"`), generates and saves the Story Bible on the created story, and returns `"story_bible"` in the response (and inside `"story"`).

---

## Part C: Story Bible API & Seamless Act Progression (No Manual Advance Button)

### C1. Story Bible Endpoints
- `GET /api/stories/{story_id}/story-bible` -> `200 {"story_bible": {...}}` (`404` if missing).
- `PUT /api/stories/{story_id}/story-bible` -> validates & saves `premise`, `structure_mode`, `acts`, `world_rules` (preserving valid `current_act` or resetting to first act if structure changed; `400` on invalid input, `404` if story missing). Returns `{"story": ..., "story_bible": {...}}`.
- `POST /api/stories/{story_id}/story-bible/generate` -> generates a Story Bible with Ollama from the story's setup/memory/messages (optional `structure_mode`; blank/auto uses 1-in-7 Kishōtenketsu), saves it, and returns `{"story": ..., "story_bible": {...}, "model": ...}`.

### C2. Seamless Act Progression (No Manual Advance Button)
- **No manual "Advance Act" button** in the UI.
- `maybe_advance_story_act(store, story, ollama_client, model) -> StoryBible | None`:
  - Only runs when the story has a structured Story Bible (`three_act` or `kishotenketsu`) and `current_act` is not already the final act.
  - Sends a compact JSON-mode prompt to Ollama asking whether the current act's goal has clearly been fulfilled based on recent messages (`{"advance": true/false}`).
  - If `advance` is `true`, silently updates `current_act` to the next act in SQLite and returns the updated `StoryBible`.
  - Best-effort: any LLM or parse error is logged and ignored (never breaks chat or auto-memory).
- **Triggers:**
  1. Automatically after every **3rd assistant message** in a story (`assistant_count % 3 == 0`) during `POST /api/stories/{story_id}/messages` and `POST /api/stories/{story_id}/messages/stream` (before emitting `done`, so the updated `story.story_bible` flows straight back to the UI!).
  2. During `POST /api/stories/{story_id}/auto-memory` ("Auto-update from story").

---

## Part D: Auto-Update From Story Bug Fix (New Named Characters)

- Update `build_auto_memory_messages()` in `app/prompts.py` to explicitly instruct the model:
  - Scan the entire conversation transcript for **every** named character who appears or is introduced.
  - Keep existing character names exactly as they are AND **create a new character entry** (with `name`, `notes`, and `appearance` inferred from the transcript, or `""` if not described) for every newly named character not yet in `Existing characters`.
- Ensure `POST /api/stories/{story_id}/auto-memory` safely handles optional/null `notes`/`appearance` and inserts every new named character (case-insensitive dedup against existing cast), while also accepting an optional `new_characters` array if a model emits one alongside `characters`.

---

## Part E: Mobile-First Story Bible UI (`index.html`, `app.js`, `styles.css`)

- Rename `#story-details-button` label to **Story Bible**.
- Inside `#story-details-panel` (keeping all existing IDs `#story-memory-form`, `#character-list`, `#character-form`, etc.):
  - Add a responsive mobile-friendly tab strip (`Arc & Rules`, `Memory & Cast`) so users can switch cleanly on a phone screen without scrolling through a wall of forms (all existing DOM elements stay mounted in the panel, toggled cleanly via `hidden`).
  - **Arc & Rules section (`#story-bible-section`):**
    - Shows the active structure badge (`Freeform`, `Three-Act`, `Kishōtenketsu`) and a visual **Act Tracker** listing each act and its goal, highlighting the **Current Act** (so the player can peek/"cheat" to see where they are and what the current act is building toward — with **no** manual Advance button!).
    - Editable **Premise**, **Structure** selector, **Act Goals** (when structured), and **World Rules** (with Hard constraint toggle + add/remove).
    - **Save Story Bible** and **Generate Story Bible** buttons.
  - **Memory & Cast section:** Houses the existing Story Memory & Setup form and Characters/Portraits cards cleanly under the `Memory & Cast` heading.
