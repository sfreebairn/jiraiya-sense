# Spec 11: Scene Prompt Grounding

Branch: `feat/local-image-generation` (Draft PR #26)

Tests: `tests/test_scene_prompt_grounding.py` (25 tests, written first; 18 fail before the implementation, 7 are guards that already pass).

## 1. Problem (live phone test)

Sean generated a photo for a long train-car scene. The **Prompt:** caption was:

```text
photorealistic photo, three people, medium wide shot, Kiki: 5'9", small waist, ..., Orsimer: white American male. 6'6" 300 lbs ... In the city he
```

and the image showed three girls standing on a street. Three things went wrong:

1. **Fallback instead of Ollama's summary.** The prompt is the raw fallback
   (`Name: appearance` text copied verbatim), so Ollama's visual summary was
   not used.
2. **Absent cast member included.** `Orsimer` is in the story's Cast but is not
   in this scene. The fallback lists every cast member with an appearance, so
   Orsimer's appearance was injected.
3. **Appearances crowded out the scene.** Kiki's appearance (~41 words) plus
   Orsimer's (~19 words) used up the whole 70-word cap, so the train-car scene
   text was cut off entirely (the prompt ends mid-bio at "In the city he",
   which is why SDXL drew a city street).

Note on "three people": `scene_person_count` already counts a cast member only
when their name appears in the target message. The "three people" label in this
prompt comes from the words "crowd of men" / "group of men" in the scene, which
count as 3. Leave that crowd/group heuristic as it is.

## 2. Rules

- All **699 existing tests must stay green**. Do not edit anything in `tests/`.
- No new pip dependencies. 100% local.
- Keep the existing fallback order: style, then cast appearances, then the
  scene text without dialogue (existing tests require the appearance to come
  before the scene text).
- Keep `MAX_SCENE_PROMPT_WORDS = 70` and the final `limit_prompt_words` cap.

## 3. Fix 1: only cast members who are in the scene

Add a helper in `app/prompts.py` (name suggestion: `scene_cast_characters`):

```python
def scene_cast_characters(characters, target_message, recent_messages=()) -> list
```

A cast character is **mentioned** in a text when the character's name appears
there as a whole word, case-insensitively (same matching as
`scene_person_count`: `(?<!\w)name(?!\w)`).

Selection rule, applied to the target message:

1. If the target message mentions **at least one** cast character, return only
   the mentioned cast characters (keep their original order).
2. Else if the target message mentions **none** and the story has **exactly
   one** cast character, return that one character. (Pronoun-only scenes; this
   keeps `ScenePromptBuilderTests.test_includes_character_appearance` green,
   whose target "A lantern swings above the ledger." does not name Old Bram.)
3. Else if the target message mentions none and the story has **two or more**
   cast characters, look at `recent_messages` (the messages before the target,
   newest first) and return the cast characters mentioned in the most recent
   earlier message that mentions any cast character.
4. Else return an empty list.

Use this selection in two places:

- **Fallback prompt** in `finalize_scene_prompt(..., from_model=False)`: build
  the `Name: appearance` list from the selected characters only, never from
  the whole cast. `finalize_scene_prompt` has no recent messages today; add an
  optional keyword argument `recent_messages=()` (default keeps old callers
  working) and pass the earlier messages from `app/routes/images.py`.
- **Ollama request** in `build_scene_image_prompt_messages`: the
  "Character appearances:" section lists only the selected characters.

`scene_person_count` must keep counting only cast members named in the target
scene (it already does). Do not count absent cast members.

## 4. Non-cast / background people (Sean's extra requirement)

Background people who are not in the Cast (for example unnamed men or
bystanders described earlier in the story) must still be described accurately
when they appear in the target message.

- `build_scene_image_prompt_messages` must keep sending the story's
  `setup_prompt`, `story_memory`, and the recent messages (it already does),
  and `app/routes/images.py` must keep passing the last few messages before
  the target (currently the 5 before it, plus the target) — guard tests check
  this.
- Add an instruction to the system message telling Ollama: when the target
  scene includes people who are **not** in the Cast list (background
  characters, bystanders, unnamed people such as "the men" or "the foreign
  man"), describe how they look using details from **Story Memory**, the
  **Story setup**, and the **recent story context**; do not invent a different
  look, and do not replace them with Cast members who are not in the scene.
  Only Cast members present in the target scene may be described from the
  Cast appearances.
- The fallback prompt keeps the scene text excerpt, which carries the
  background people as the scene describes them. Do not add absent cast
  members in their place.

## 5. Fix 2: fallback word budget keeps the scene

In the fallback branch of `finalize_scene_prompt`:

- Cap each selected character's appearance snippet to **at most 15 words**
  (cut at a word boundary; trim trailing punctuation/commas).
- Reserve room for the scene: after the style prefix, the capped appearances,
  and up to **5 words** reserved for an inserted headcount/framing phrase
  (for example "three people, medium wide shot"), the rest of the 70 words is
  the scene budget. The scene budget must be at least **24 words** whenever
  the dialogue-stripped scene has 24 or more words; if the appearances do not
  leave that much, shorten the appearance snippets further (below 15 words)
  before dropping scene words.
- If the dialogue-stripped scene is longer than the scene budget, use an
  excerpt of at most that many words taken from the scene (the beginning of
  the scene is acceptable). Never let the appearance text push every scene
  word out.
- The final prompt, after headcount/framing insertion and
  `limit_prompt_words`, must be at most 70 words and must still contain scene
  words.

Required outcome for Sean's case: a fallback for the train scene with Kiki
(long appearance) and Orsimer (not in the scene) contains no "Orsimer" and no
"In the city", and contains scene words such as "train".

## 6. Fix 3: fewer unnecessary fallbacks, and logging

`parse_image_prompt_response` must additionally accept these usable replies
and always return a dict whose `"positive_prompt"` is a non-empty **string**:

1. JSON objects that use another key for the prompt: `"prompt"`,
   `"positive"`, `"description"`, or `"image_prompt"` (case-insensitive),
   when `"positive_prompt"` is missing.
2. A `"positive_prompt"` (or alias) whose value is a list of strings: join the
   items with ", ".
3. Markdown-bold or otherwise decorated labels, for example
   `**Positive Prompt:** watercolor, sailor, pier` and
   `**Negative Prompt:** blurry`.
4. An introductory line before a tag list, for example
   `Here is the prompt:\nA woman, red hair, pier, dusk, wide shot`: drop the
   intro line (a short line ending in ":") and return the tags.
5. A truncated JSON reply that starts with `{` and contains a
   `"positive_prompt"` string but was cut off before the closing brace
   (can happen with the 220-token limit): recover the string value.
6. A plain visual description in prose with no commas, for example
   `A weathered sailor in a yellow raincoat waves from the pier.`, when it
   has at least 6 words and is not a refusal.

It must still return `None` for empty replies, refusals/apologies (starting
with sorry, I can't, I cannot, I'm unable, as an AI, unfortunately, ...),
JSON arrays such as `[1, 2]`, and replies with no usable prompt text. Every
existing parser test must stay green.

Logging in `app/routes/images.py`: whenever the scene fallback prompt is used
(Ollama reply unusable, empty, or both attempts aborted), call
`logger.warning(...)` with a short reason and a short preview (about the first
200 characters) of Ollama's reply, so Sean can see fallbacks in the server
console. Do not log a fallback warning when Ollama's prompt is used.

## 7. Done when

- `.venv\Scripts\python.exe -m unittest discover -s tests` passes (699
  existing + all tests in `tests/test_scene_prompt_grounding.py`).
- `node --check app/static/app.js` still passes.
