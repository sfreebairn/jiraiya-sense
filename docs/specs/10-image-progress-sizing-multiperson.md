# Spec 10: Photo Progress %, Compact Photos, and Multi-Person Framing

Branch: `feat/local-image-generation` (Draft PR #26)

Tests: `tests/test_image_progress_sizing_multiperson.py` (31 tests, written first;
25 fail before the implementation, 6 are guards that already pass).

## 1. Goal

After the second live GTX 1080 Ti phone test, Sean asked for three things:

1. **Live progress %** in the browser while a photo is being generated.
2. **Smaller photos**: inline chat photos are too large on the PC screen, and
   renders can be smaller/faster (768x768, 24 steps).
3. **Multi-person scenes**: photos show only one person even when the prompt
   mentions more.

Everything stays 100% local. **No new pip dependencies**: `websockets` is
installed only as a transitive dependency of `uvicorn[standard]` and is not
listed in `requirements.txt`, so the ComfyUI WebSocket listener must use the
Python standard library only (`socket`, `ssl`, `struct`, `base64`, ...).
`git pull` + `.start.bat` must work without re-running `pip install`.

## 2. Rules

- All **668 existing tests must stay green**.
- Do not change anything in `tests/` except one allowed edit:
  `tests/test_repeat_abort_sdxl_settings.py`, class
  `StartScriptRenderSettingsTests.test_lustify_defaults_set_when_unset`,
  currently expects `COMFYUI_WIDTH`/`COMFYUI_HEIGHT` = `"1024"` and
  `COMFYUI_STEPS` = `"28"` in `scripts/start.ps1`. Change only those three
  expected values to `"768"`, `"768"`, `"24"`. Leave every other
  assertion in that file alone (the `Settings` defaults of 768/768/20 and
  the request/env tests are unrelated).
- Keep zero `innerHTML` usage in `app/static/app.js`; `node --check app/static/app.js`
  must pass.
- `tests/test_local_image_generation.py` asserts `.message-image` has
  `max-width: 100%`, so keep that declaration and add the cap with other
  properties (see 4).

## 3. Live progress %

### 3.1 Progress state: `app/images/progress.py`

`ImageProgress`, a thread-safe object (the image route is a sync `def` running
in FastAPI's threadpool while the browser polls). It may live on
`app.state.image_progress` (created lazily is fine).

- `snapshot() -> dict` with keys `active` (bool), `story_id`, `message_id`,
  `stage`, `step`, `total_steps`, `percent`.
- Idle snapshot is exactly:
  `{"active": false, "story_id": null, "message_id": null, "stage": "idle", "step": 0, "total_steps": 0, "percent": 0}`.
- `begin(story_id, message_id)` starts tracking in stage `prompting` and
  returns an ownership token. If a job is already tracked it returns `None`
  and leaves the state alone (a second request that gets HTTP 409 must not
  overwrite or reset the running job's progress).
- `set_stage(token, stage, total_steps=None)` and
  `set_render_step(token, step, total_steps)` ignore `None` or stale tokens.
- `finish(token)` resets to idle only for the owning token.
- Stages and percents:
  - `prompting`: 5-10% (tests use 8)
  - `unloading`: 15%
  - `rendering`: `step/total_steps` mapped linearly onto 15%-95%
    (0/24 -> 15, 12/24 -> 55, 24/24 -> 95)
  - `saving`: 98%
  - `idle`: 0

### 3.2 Route lifecycle (`app/routes/images.py`)

In `POST /api/stories/{story_id}/messages/{message_id}/image`, after the
story/message/model are validated:

1. `begin` -> `prompting` (while Ollama writes the image prompt).
2. `unloading` just before `vram_manager.run_image_job`.
3. `rendering` (with the requested `steps` as `total_steps`) when the ComfyUI
   render starts.
4. `saving` after the PNG bytes come back, before writing the file.
5. `finish` in a `finally:` so success and every error end idle.

Pass a `progress_callback(step, total)` to
`comfyui_client.generate_image` that calls `set_render_step`. Only pass it if
the client's `generate_image` accepts it (check with `inspect.signature`, or
accept `**kwargs`), because test fakes and older clients may not.

`GET /api/images/progress` returns the snapshot JSON. Register it so it is
not swallowed by `GET /api/images/{filename}` (that route already rejects
names without `.png`, but keep serving `/api/images/<file>.png` working).

### 3.3 ComfyUI progress source

- `ComfyUIClient.generate_image` gets a new optional keyword argument
  `progress_callback=None`.
- When a callback is given **and `self.transport is None`** (real network;
  tests use custom `httpx.BaseTransport` and must never open sockets),
  create a `client_id` (uuid hex), start a stdlib WebSocket listener on
  `ws://<comfyui host>/ws?clientId=<client_id>` **before** `POST /prompt`,
  and send `{"prompt": workflow, "client_id": client_id}` so ComfyUI sends
  progress to this client. Stop the listener in `finally:`.
- Without a callback, or with a custom transport, behave exactly as today
  (no `client_id`, HTTP `/history/{prompt_id}` polling decides completion).
- New module `app/images/comfy_ws.py`:
  - `parse_progress_message(message) -> (step, total, prompt_id) | None`
    accepts a JSON `str`/`bytes` or dict; returns the ints for
    `{"type": "progress", "data": {"value": step, "max": total, "prompt_id": ...}}`
    (`prompt_id` may be `None`); returns `None` for other message types,
    `max <= 0`, non-numeric values, invalid JSON, or binary data.
  - `ComfyProgressListener(base_url, client_id, on_progress)` with
    `start()` (daemon thread) and `stop()`. Implements the minimal RFC 6455
    client: HTTP upgrade handshake, reads text/binary/continuation frames,
    answers pings with pongs, handles close. Calls
    `on_progress(step, total, prompt_id)` for progress events and ignores
    binary preview frames.
  - Any failure (connection refused, handshake rejected, dropped socket) is
    swallowed and logged at info level; `start()`/`stop()` never raise.
    Rendering still completes through HTTP polling.

### 3.4 Browser (`app/static/app.js`)

While a photo request is in flight in `generatePhoto`:

- Poll `GET /api/images/progress` about every 600 ms (use `fetch` directly,
  not `request()`, so polling failures do not show the error banner; use
  `cache: "no-store"`).
- Update the clicked button's `textContent` (never `innerHTML`):
  - `prompting`: `Writing prompt… 8%`
  - `unloading`: `Freeing VRAM… 15%`
  - `rendering`: `Rendering… 55% (12/24)` (omit the step part if
    `total_steps` is 0)
  - `saving`: `Saving… 98%`
  - idle/unknown: leave the current "Freeing VRAM & generating..." text.
- Only apply updates when `active` is true and `message_id` matches the
  message being generated (or is null).
- Stop polling in the existing `finally:` block (clear the timer) before the
  button label is restored.

## 4. Image size

- `app/static/styles.css`, `.message-image`: keep `max-width: 100%` and add
  `width: min(100%, 340px);`, `max-height: 360px;`, `height: auto;`,
  `object-fit: contain;`. Tapping still opens the full-screen lightbox
  (`#lightbox-image` stays full resolution).
- `scripts/start.ps1`: change the Lustify defaults to
  `COMFYUI_WIDTH` = `"768"`, `COMFYUI_HEIGHT` = `"768"`,
  `COMFYUI_STEPS` = `"24"`; keep `CFG 5.0`, `dpmpp_2m_sde`, `karras`, and keep
  only setting a value when its environment variable is unset or blank.
  Update the nearby comment. Keep PowerShell 5.1 compatible syntax.
  Then update the one allowed existing test described in section 2.

## 5. Multi-person scene framing

In `app/prompts.py`:

- `build_scene_image_prompt_messages`: add instructions that when two or
  more people appear in the target scene, the prompt must put the exact
  headcount and a wide framing right after the visual style, for example
  `two people, medium wide shot` or `three people, wide shot`; keep all of
  them clearly visible (never a close-up or portrait of one person); briefly
  describe each person's distinct appearance and relative position.
- Detect how many people are in the scene from:
  - explicit headcounts in the target scene or prompt: `two people`,
    `3 people`, `2girls`, `1boy 1girl`, `couple`, `group`, ...
  - two or more cast character names mentioned in the target scene;
  - the player insert: a cast character named in the scene together with
    `you`/`your` in the scene counts as that character plus the user;
  - paired subject nouns such as `a man and a woman`.
  - A single cast member merely existing in the story does **not** make a
    scene multi-person, and a cast member not mentioned in the scene is not
    counted. Existing solo tests (one character "Old Bram", scene
    "Old Bram waves from the pier, holding a wet ledger.") must stay solo.
- `finalize_scene_prompt` (both `from_model=True` and the fallback
  `from_model=False`): when 2+ people are detected and the positive prompt
  has no multi-person headcount cue, insert `<n> people, medium wide shot`
  (use `wide shot` for 4+) right after the style tag, for example
  `photorealistic photo, two people, medium wide shot, ...`. If the prompt
  already has a headcount but no wide framing (for example
  `three people at a table`), add a wide framing after the headcount without
  duplicating the headcount. If it already has headcount and wide framing,
  leave it unchanged. Keep the ~70 word cap.
- Add `multi_person_negative_prompt(negative_prompt) -> str` that appends
  `solo, single person, close-up, headshot, portrait` (skipping terms already
  present).
- In `app/routes/images.py`, after `finalize_scene_prompt`, when the scene
  has 2+ people, extend `negative_prompt` with
  `multi_person_negative_prompt` so Lustify SDXL avoids collapsing into a
  solo close-up. Solo scenes keep their negative prompt unchanged. The saved
  `image_prompt` / response `positive_prompt` is the finalized prompt.

## 6. Done when

- `.venv/bin/python -m unittest discover -s tests`: all 699 tests pass
  (668 existing + 31 new), with only the allowed edit to
  `test_repeat_abort_sdxl_settings.py`.
- `node --check app/static/app.js` passes.
- `scripts/start.ps1` prints
  `Image settings: 768x768, 24 steps, CFG 5.0, dpmpp_2m_sde/karras`.
- Commit and push to `feat/local-image-generation` (Draft PR #26, do not merge).
