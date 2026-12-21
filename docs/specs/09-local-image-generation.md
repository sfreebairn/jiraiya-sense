# Spec 09: Local Image Generation & VRAM Handoff (Issues #21-#24)

Issues:
- #21 Add ComfyUI local adapter, health check, and Windows setup check
- #22 Add GPU VRAM handoff manager (unload Ollama before ComfyUI)
- #23 Add story-driven scene prompt builder and image generation API
- #24 Add mobile UI for inline scene photos and one-tap Generate photo

Milestone 3: Local Image Generation & VRAM Handoff (Issue #25, character
reference portraits / IP-Adapter, comes after this slice.)

Tests: `tests/test_local_image_generation.py`

## 1. Goal

Let Sean tap **Generate photo** on an assistant message on his phone and see
a real, locally generated scene photo inline in the chat. The flow is:

1. The local Ollama model (while it is already warm) turns the target
   message, nearby story context, the story's visual style, and the cast's
   **Appearance (for photos)** into a positive/negative image prompt.
2. Ollama's model is unloaded from the GTX 1080 Ti (11 GB VRAM).
3. Local ComfyUI (`http://127.0.0.1:8188`) renders the image.
4. The PNG is saved under `data/images/` (gitignored), stored on the
   message, and served back to the phone.

Everything runs 100% locally. No new third-party dependencies (use the
already-installed `httpx` and `fastapi`).

## 2. Scope and rules

New files:
- `app/images/__init__.py`
- `app/images/comfyui.py` (#21)
- `app/images/vram.py` (#22)
- `app/routes/images.py` (#21 health, #23 API)

Changed files:
- `app/config.py` (#21)
- `app/setup_check.py` (#21)
- `app/storage/sqlite.py` (#23)
- `app/prompts.py` (#23)
- `app/schemas.py` (`GenerateImageRequest`) (#23)
- `app/main.py` (register the images router, attach state) (#21/#23)
- `app/static/index.html`, `app/static/app.js`, `app/static/styles.css` (#24)
- `README.md` (optional: ComfyUI setup notes, see 3.6)

Rules:
- **Do not change anything in `tests/`.** All **481 existing tests must
  stay green**, plus every new test in
  `tests/test_local_image_generation.py`.
- Do not add dependencies. Do not change `app/llm/ollama.py`.
- Keep zero `innerHTML` usage in `app.js`.
- Two existing tests constrain this slice; the design below already respects
  them:
  - `tests/test_baseline.py::LoadSettingsTests::test_defaults` compares the
    whole `Settings` object, so any new settings field must have a default
    equal to its no-environment value.
  - `tests/test_setup_check.py` asserts `run_checks()` returns exactly
    `["Python", "Git", "NVIDIA GPU", "Ollama CLI", "Ollama server"]`,
    so the ComfyUI check must **not** be added to `run_checks()` (see 3.5).

## 3. Section 1 - Config & ComfyUI adapter (#21)

### 3.1 `app/config.py`

Add three fields to `Settings` (keep every existing field, including
`image_backend_url`):

| Field | Env var | Default |
| --- | --- | --- |
| `comfyui_url: str` | `COMFYUI_URL`, else `IMAGE_BACKEND_URL`, else default | `"http://127.0.0.1:8188"` |
| `comfyui_checkpoint: str` | `COMFYUI_CHECKPOINT` | `""` (auto-pick first installed) |
| `images_dir: str` | `IMAGES_DIR`, else `<DATA_DIR>/images` | `"data/images"` |

- Blank env values count as unset (same as the existing `_env` helper).
- `image_backend_url` keeps its current behaviour (reads
  `IMAGE_BACKEND_URL`, default `http://127.0.0.1:8188`).
- Use forward slashes for the `images_dir` default
  (`f"{data_dir.rstrip('/\\')}/images"`) so it is `"data/images"` on
  Windows too.

### 3.2 `app/images/comfyui.py`

```python
class ComfyUIError(Exception): ...
class ComfyUIConnectionError(ComfyUIError): ...

class ComfyUIClient:
    def __init__(self, base_url: str, timeout: float = 300.0,
                 transport: httpx.BaseTransport | None = None,
                 poll_interval: float = 0.5,
                 generation_timeout: float = 300.0) -> None: ...
```

- Use `httpx`, mirroring `app/llm/ollama.py` (each call opens an
  `httpx.Client(timeout=..., transport=self.transport)`; the optional
  `transport` lets tests use `httpx.MockTransport`). `base_url` is stored
  without a trailing slash.
- `httpx.TransportError` / `httpx.RequestError` (refused, timeout, DNS)
  becomes `ComfyUIConnectionError`. A non-2xx status becomes `ComfyUIError`
  (include the status code in the message).

Methods:

1. `health() -> dict`: `GET /system_stats`, returns the decoded JSON dict.
   Raises `ComfyUIConnectionError` when unreachable, `ComfyUIError` on
   non-2xx.
2. `list_checkpoints() -> list[str]`: `GET /object_info/CheckpointLoaderSimple`
   and returns
   `data["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]`
   (a list of file names). If that shape is missing, return `[]` (or raise
   `ComfyUIError`; either is fine, but never crash with `KeyError`).
3. `build_txt2img_workflow(positive_prompt, negative_prompt, checkpoint, width=768, height=768, steps=20, cfg=7.0, seed=None) -> dict`:
   a standard ComfyUI API-format prompt graph. Node ids may be any strings;
   the graph must contain:
   - `CheckpointLoaderSimple` with `inputs.ckpt_name = checkpoint`
   - two `CLIPTextEncode` nodes, one with `inputs.text = positive_prompt`,
     one with `inputs.text = negative_prompt`, both with
     `inputs.clip = [<checkpoint node id>, 1]`
   - `EmptyLatentImage` with `inputs.width`, `inputs.height`,
     `inputs.batch_size = 1`
   - `KSampler` with `steps`, `cfg`, `seed` (if `seed is None`, use a random
     integer), `sampler_name` (e.g. `"euler"`), `scheduler` (e.g.
     `"normal"`), `denoise = 1`, and links `model` -> checkpoint node output 0,
     `positive` -> positive encode, `negative` -> negative encode,
     `latent_image` -> empty latent
   - `VAEDecode` with `samples` -> KSampler output 0 and `vae` -> checkpoint
     node output 2
   - `SaveImage` with `images` -> VAEDecode output 0 and a
     `filename_prefix` (e.g. `"jiraiya_sense"`)

   Each node is `{"class_type": ..., "inputs": {...}}`.
4. `generate_image(positive_prompt, negative_prompt, checkpoint=None, width=768, height=768, steps=20, cfg=7.0, seed=None) -> bytes`:
   1. Resolve the checkpoint: use `checkpoint` if non-blank; otherwise call
      `list_checkpoints()` and use the first one; if none are installed,
      raise `ComfyUIError` mentioning that no checkpoint is installed.
   2. `POST /prompt` with JSON body `{"prompt": <workflow>}` (a
      `client_id` is optional). Read `prompt_id` from the response; if
      ComfyUI rejects the workflow (non-2xx or an `error` / `node_errors`
      without a `prompt_id`), raise `ComfyUIError`.
   3. Poll `GET /history/{prompt_id}` every `poll_interval` seconds until
      `history[prompt_id].outputs` contains an `images` list with at least one
      entry `{"filename", "subfolder", "type"}`. Give up after
      `generation_timeout` seconds with `ComfyUIError`. If the history entry
      reports a failed status (`status.status_str == "error"`), raise
      `ComfyUIError`.
   4. `GET /view` with query params `filename`, `subfolder`, `type` and
      return the raw response bytes (PNG).

### 3.3 `app/images/__init__.py`

Export at least `ComfyUIClient`, `ComfyUIError`, `ComfyUIConnectionError`,
`VRAMManager`, and `VRAMBusyError` (re-exports are convenient; tests import
from the submodules directly too).

### 3.4 `GET /api/images/health` (in `app/routes/images.py`)

Always returns HTTP `200`, even when ComfyUI is offline:

```json
{
  "available": true,
  "url": "http://127.0.0.1:8188",
  "checkpoints": ["dreamshaper_8.safetensors"],
  "selected_checkpoint": "dreamshaper_8.safetensors",
  "error": null
}
```

- `url` is `settings.comfyui_url`.
- Online: `available: true`, `checkpoints` from `list_checkpoints()`,
  `selected_checkpoint` = `settings.comfyui_checkpoint` if set, else the
  first installed checkpoint, else `""`.
- Offline or error: `available: false`, `checkpoints: []`,
  `selected_checkpoint` = configured checkpoint or `""`, and `error` is a
  short human-readable string. Never a 500.

### 3.5 `app/setup_check.py`

Add `check_comfyui(comfyui_url: str | None = None, fetch_stats=None) -> CheckResult`:

- Default URL: `load_settings().comfyui_url`.
- `fetch_stats(url)` is injectable for offline tests (default: `GET {url}/system_stats`
  with `httpx`, short timeout).
- Reachable: `CheckResult("ComfyUI", "ok", ...)`.
- Not reachable or error: `CheckResult("ComfyUI", "warn", ...)` with a
  setup hint (for example "start ComfyUI (run_nvidia_gpu.bat) and put a
  checkpoint in ComfyUI/models/checkpoints"). **Never `"fail"`**, so a
  missing ComfyUI never fails the chat setup.
- **Do not add it to `run_checks()`** (an existing test pins that list).
  Instead, `main()` prints the ComfyUI result as an extra line after the
  normal report (for example `[WARN] ComfyUI  not reachable at ...`), and
  a ComfyUI warning never changes the exit code. Existing `main()` tests
  only check the exit code and that `"Python"` is printed.

### 3.6 README (optional, not tested)

Short Windows notes: download the ComfyUI portable build, start it with
`run_nvidia_gpu.bat` (listens on `127.0.0.1:8188`), put an SD 1.5 / SDXL
checkpoint that fits 11 GB VRAM in `ComfyUI\models\checkpoints`, and the new
env vars `COMFYUI_URL`, `COMFYUI_CHECKPOINT`, `IMAGES_DIR`.

### 3.7 Wiring in `create_app()`

```python
def create_app(settings=None, ollama_client=None, story_store=None,
               comfyui_client=None, vram_manager=None) -> FastAPI:
```

- `app.state.comfyui_client` = `comfyui_client` or
  `ComfyUIClient(app.state.settings.comfyui_url)`.
- `app.state.vram_manager` = `vram_manager` or a new `VRAMManager()`.
- `app.include_router(images_router)` alongside chat, stories, characters.
- Existing positional/keyword callers of `create_app` keep working.

## 4. Section 2 - GPU VRAM handoff manager (#22)

`app/images/vram.py`:

```python
class VRAMBusyError(Exception): ...

class VRAMManager:
    def __init__(self) -> None: ...
    def run_image_job(self, ollama_client, model_to_unload: str | None, job_fn): ...
    @property
    def busy(self) -> bool: ...   # optional
```

- Internally a `threading.Lock`. `run_image_job` calls
  `lock.acquire(blocking=False)`; if it fails (another image job is
  running), raise `VRAMBusyError` immediately. The route maps it to
  HTTP `409`.
- After acquiring:
  1. If `model_to_unload` is truthy/non-blank, call
     `ollama_client.unload_model(model_to_unload)` (sends `keep_alive: 0`).
     **Unload errors are non-fatal:** catch any `Exception` from
     `unload_model` (Ollama down, model not loaded), log it with
     `logging`, and continue with the image job.
  2. If `model_to_unload` is `None` or blank, skip unloading.
  3. Call `result = job_fn()` and return `result`.
- `finally`: always release the lock, even when `job_fn()` (or anything
  else) raises. Exceptions from `job_fn()` propagate to the caller.
- Out of scope for this slice: calling ComfyUI `POST /free` before chat.
  ComfyUI keeps models loaded but Ollama reloads on demand; revisit if the
  1080 Ti runs out of memory in practice.

## 5. Section 3 - Scene prompt builder & image API (#23)

### 5.1 Storage: `StoryStore.set_message_image`

```python
def set_message_image(self, story_id: int, message_id: int, image_path: str) -> Message:
```

- Raises `StoryNotFoundError` if the story doesn't exist.
- Raises `MessageNotFoundError` if the message doesn't exist or belongs to
  a different story. (Both are `LookupError` / `KeyError` subclasses.)
- Updates `messages.image_path` and returns the updated `Message`.

**Storage format (decided):** `messages.image_path` stores the bare file
name only, e.g. `story_3_msg_12_a1b2c3d4.png`. The API returns
`image_url = "/api/images/" + filename`. The UI builds the same URL from
`message.image_path` when loading a story.

### 5.2 Prompt builder: `app/prompts.py`

```python
def build_scene_image_prompt_messages(story, characters, recent_messages, target_message) -> list[dict[str, str]]:
```

Returns Ollama chat messages (system + user) instructing the local LLM to
reply with ONLY `{"positive_prompt": "...", "negative_prompt": "..."}`.
The combined text must include:
- the target message's content (scene and action),
- the story's visual style (`story.style`),
- each character's name and non-blank `appearance`,
- recent context (the `recent_messages` contents) and, if non-blank, the
  story memory.

Guidance for the LLM: describe one still image (subject, setting, lighting,
composition, style), use English, no dialogue or story text in the image.

The route calls `ollama_client.chat(model=..., messages=..., format="json")`
and parses with the existing `parse_json_object`.

### 5.3 `POST /api/stories/{story_id}/messages/{message_id}/image`

Optional JSON body (no body, empty body, and `{}` are valid):

```python
class GenerateImageRequest(BaseModel):
    model: str | None = None
    checkpoint: str | None = None
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    cfg: float | None = None
```

Steps, in this order:

1. Load the story (`404` if missing). Find the message among
   `store.list_messages(story_id)` (`404` if missing or in another story).
2. Resolve the LLM model with `resolve_model(request.model, story.model, settings.ollama_model)`;
   if still blank, use the first installed Ollama model (`list_models()`);
   if none, `400`.
3. **Prompt while Ollama is warm:** call
   `ollama_client.chat(model=resolved_model, messages=build_scene_image_prompt_messages(story, store.list_characters(story_id), recent_messages, target_message), format="json")`.
   `recent_messages` = up to the last 6 messages up to and including the
   target message.
   - `OllamaConnectionError` -> `503`.
   - `OllamaError` -> `502`.
   - Parse with `parse_json_object`. If the result has a non-blank string
     `positive_prompt`, use it; `negative_prompt` is used if it is a string,
     else the default negative. **Fallback (decided):** if the reply is not
     usable JSON, build the positive prompt locally from the target message
     content, the visual style, and the characters' appearances, and use the
     default negative prompt. Default negative:
     `"blurry, low quality, deformed, extra limbs, text, watermark, signature"`.
4. **Generate inside the VRAM handoff:** define a job that calls
   `comfyui_client.generate_image(positive_prompt, negative_prompt, checkpoint=..., ...)`
   (checkpoint = request `checkpoint` or `settings.comfyui_checkpoint` or
   `None`; width/height/steps/cfg from the request when given, otherwise
   client defaults 768x768, 20, 7.0) and run
   `png_bytes = vram_manager.run_image_job(ollama_client, resolved_model, job)`,
   so Ollama is unloaded **before** ComfyUI runs.
   - `VRAMBusyError` -> `409`
   - `ComfyUIConnectionError` -> `503` (detail should mention ComfyUI,
     e.g. "ComfyUI is not reachable at ...")
   - `ComfyUIError` -> `502`
   - On any error nothing is written and the message's `image_path` is
     unchanged.
5. Save: create `images_dir` if needed, write the PNG bytes to
   `story_{story_id}_msg_{message_id}_{uuid4().hex[:8]}.png`, then
   `store.set_message_image(story_id, message_id, filename)`. Regenerating
   replaces `image_path` with the new file name (old files may stay).
6. Return HTTP `200`:

```json
{
  "message": {"id": 12, "story_id": 3, "role": "assistant", "content": "...", "image_path": "story_3_msg_12_a1b2c3d4.png", "created_at": "..."},
  "image_url": "/api/images/story_3_msg_12_a1b2c3d4.png",
  "positive_prompt": "...",
  "negative_prompt": "..."
}
```

Because this is a sync `def` route, FastAPI runs it in a threadpool, so a
long generation does not block other requests, and the non-blocking VRAM
lock gives a clean `409` for overlapping image requests.

### 5.4 `GET /api/images/{filename}`

- Serve `images_dir / filename` with `media_type="image/png"`.
- Guard: only allow names matching `^[A-Za-z0-9][A-Za-z0-9._-]*\.png$`
  (so no `..`, `/`, `\`, leading dots/hidden files, or non-PNG files);
  also confirm the resolved path is inside `images_dir`. Invalid names ->
  `400` (a `404` is also acceptable for names containing encoded slashes,
  since the router won't match them).
- Valid name but file missing -> `404`.
- A missing image file after rollback/delete must not break anything else
  (the UI simply shows a broken-image icon at worst).

## 6. Section 4 - Mobile UI (#24)

### 6.1 `app/static/index.html`

Add a hidden full-screen lightbox near the end of `<body>`:

```html
<div class="image-lightbox" id="image-lightbox" role="dialog" aria-modal="true" aria-label="Scene photo" hidden>
  <button class="lightbox-close-button" id="lightbox-close-button" type="button" aria-label="Close photo">&times;</button>
  <img id="lightbox-image" src="" alt="Generated scene illustration">
</div>
```

### 6.2 `app/static/app.js`

- In `renderMessages()`, for each **assistant** message:
  - If `message.image_path` is set, append
    `<img class="message-image" src="/api/images/<filename>" alt="Generated scene illustration" loading="lazy">`
    (create with `document.createElement`). If `image_path` already starts
    with `/`, use it as-is.
  - Append a `<button type="button" class="generate-photo-button">` labelled
    `"Generate photo"`, or `"Regenerate photo"` if the message already has
    an image.
- Clicking the button:
  - disables it and sets its label to `"Generating photo..."` (or
    `"Freeing VRAM & generating..."`); ignore taps while a photo job is
    running;
  - `POST /api/stories/{story_id}/messages/{message_id}/image` with
    `Content-Type: application/json` and body `{}`;
  - on success: update that message in `state.messages` with
    `data.message` (or set its `image_path`) and re-render, so the photo
    appears inline in the bubble and the button reads `"Regenerate photo"`;
  - on failure: show a friendly message in `#error-banner`. For `503`, say
    something like "ComfyUI isn't running on the PC. Start ComfyUI and try
    again." (showing the server `detail` is fine too); for `409`, "A photo
    is already being generated. Try again in a moment.";
  - in `finally`: re-enable the button and restore its label.
- Clicking a `.message-image` opens `#image-lightbox` showing that image
  (set `#lightbox-image`'s `src`, remove `hidden`). Clicking
  `#lightbox-close-button` or the backdrop closes it.
- Streaming replies end by calling `renderMessages()`, so new assistant
  messages get the button automatically. Loading or switching stories also
  goes through `renderMessages()`, so saved photos show up.
- Zero `innerHTML`.

### 6.3 `app/static/styles.css`

- `.generate-photo-button`: at least 44px tall touch target
  (`min-height: 44px`), secondary styling consistent with the dark UI.
- `.message-image`: `max-width: 100%`, `height: auto`, rounded corners,
  `cursor: pointer`, `display: block`.
- `#image-lightbox` / `.image-lightbox`: `position: fixed; inset: 0;` dark
  overlay, flex-centered; `#lightbox-image` fits the screen
  (`max-width`/`max-height` around 100vw/100vh); `#lightbox-close-button`
  at least 44px. Make sure `[hidden]` still hides it
  (`display: none` when hidden).
- Must not break the hide-on-scroll-down / reveal-on-scroll-up header
  behaviour.

## 7. Acceptance

- All 481 existing tests pass unmodified, plus all tests in
  `tests/test_local_image_generation.py`.
- With ComfyUI running on the PC and a checkpoint installed: tapping
  **Generate photo** on an assistant message on the phone shows a progress
  label, then an inline photo; tapping it opens full-screen; reopening the
  story shows the photo again.
- With ComfyUI stopped: `GET /api/images/health` returns
  `available: false` with HTTP 200, and **Generate photo** shows a clear
  error in the banner instead of a broken image.
