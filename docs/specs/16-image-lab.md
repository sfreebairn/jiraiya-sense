# Spec 16 — Image Lab (direct engine testing)

Issue: #33

## Goal
As Sean, I want an **Image Lab**: a standalone page, separate from the story engine, where I can test the image engines directly with my own prompt, settings, and reference images, so I can see whether bad images come from the story prompt builder or from the engine itself.

The lab never calls Ollama to write or change a prompt, never reads story, cast, or memory data, and never writes story, message, or character rows.

## Principles
- **Verbatim prompt.** The prompt and negative prompt are sent to ComfyUI exactly as typed (only leading/trailing whitespace on the prompt is trimmed to detect an empty prompt). No style prefix, no appearance injection, no word budget, no automatic negative additions (including the multi-person negative), and no default negative prompt when the field is blank.
- **References only where the engine supports them.** SDXL supports references through IP-Adapter. Flux does not (no IP-Adapter path), so the lab refuses references for Flux and the UI hides the reference picker.
- **Multiple references per run.** One run can use up to 4 reference images (for example front, side, and back views of one character, or several characters). They are applied together as **one reference set** across the whole frame.
- **No silent fallback.** The lab is a diagnostic tool. If references are requested but IP-Adapter is not available, or an upload fails, the request fails with a clear error instead of quietly rendering text-only.
- **Diagnostic output.** Every result reports exactly what was used, including the seed.

## API

All routes live in a new module `app/routes/image_lab.py` with its own `APIRouter`, included from `app/main.py`.

### `GET /api/image-lab/engines`
Returns:
```json
{
  "engines": [
    {
      "id": "sdxl",
      "label": "SDXL",
      "available": true,
      "supports_references": true,
      "max_references": 4,
      "defaults": {"width": 768, "height": 768, "steps": 20, "cfg": 7.0, "sampler": "euler", "scheduler": "normal", "negative_prompt": ""}
    },
    {
      "id": "flux",
      "label": "Flux.1",
      "available": true,
      "supports_references": false,
      "max_references": 0,
      "defaults": {"width": 768, "height": 768, "steps": 18, "cfg": 3.5, "sampler": "euler", "scheduler": "simple", "negative_prompt": ""}
    }
  ],
  "default_engine": "sdxl"
}
```
- `available`: SDXL is available when ComfyUI answers `health()` and `list_checkpoints()` returns at least one checkpoint. Flux is available when `flux_available()` is true and `list_flux_unets()` returns at least one UNet. Any exception from these checks means `available: false`. The endpoint itself always returns 200.
- `supports_references`: SDXL is true only when `ip_adapter_available()` is true (false on any exception). Flux is always false.
- `max_references`: 4 for SDXL, 0 for Flux. Constant `MAX_LAB_REFERENCES = 4`.
- SDXL defaults come from settings `comfyui_width`, `comfyui_height`, `comfyui_steps`, `comfyui_cfg`, `comfyui_sampler`, `comfyui_scheduler`.
- Flux defaults: width/height from settings; `steps` from `comfyui_flux_steps`, except 8 when the Hyper-FLUX 8-step LoRA is auto-detected (same rule as `_flux_generate_options`); `cfg` is the Flux guidance value `comfyui_flux_guidance`; sampler `euler`; scheduler `simple`.
- `default_engine` is `settings.comfyui_engine` when it is `sdxl` or `flux`, otherwise `sdxl`.

### `POST /api/image-lab/references`
- Accepts the same dependency-free formats as portrait uploads: a raw image body (`image/png`, `image/jpeg`, `image/webp`) or JSON `{"image_base64": "..."}` (data URL prefix allowed). No `python-multipart`.
- Same validation and status codes as portraits: empty or unsupported format 415, over 10 MiB 413, invalid JSON or invalid base64 400. JPEG/WEBP are converted to PNG the same way portraits do it.
- **Extract, do not duplicate:** move the shared upload helpers from `app/routes/portraits.py` (`_read_portrait_upload`, `_validate_and_normalize_portrait`, `_convert_to_png`, `_save_portrait_bytes`, size/magic constants) into a shared module such as `app/images/uploads.py`, and have both portraits and the lab use them. Existing portrait behavior and tests must not change.
- Saves the PNG under `images_dir` as `lab_ref_<hex>.png`.
- Returns 201 `{"filename": "lab_ref_<hex>.png", "url": "/api/images/lab_ref_<hex>.png"}`.

### `POST /api/image-lab/generate`
JSON body:
| field | type | default |
|---|---|---|
| `engine` | `"sdxl"` or `"flux"` | server `comfyui_engine` (fallback `sdxl`) |
| `prompt` | string, required, non-empty after trimming | — |
| `negative_prompt` | string | `""` |
| `width`, `height` | int | engine default |
| `steps` | int | engine default |
| `cfg` | float | engine default (Flux: guidance) |
| `sampler`, `scheduler` | string | engine default |
| `seed` | int or null | random `0 .. 2**32-1`, chosen by the route and always passed to ComfyUI |
| `reference_images` | list of lab reference filenames | `[]` |
| `reference_weight` | float | `0.55` |

Validation (HTTP 422, with a `detail` message that names the problem):
- Missing, empty, or whitespace-only `prompt`.
- Unknown `engine`.
- `width`/`height` not a multiple of 8, below 256, or above 1536.
- `steps` outside 1–100; `cfg` outside 0–30; `seed` outside `0 .. 2**32-1`; `reference_weight` outside 0–2.
- `reference_images` non-empty with `engine = "flux"`: message says references are not supported for Flux.
- More than `max_references` (4) references.
- A reference filename that is not a safe PNG name (`IMAGE_FILENAME` from `app/routes/images.py`), does not start with `lab_ref_`, contains path separators or `..`, or does not exist in `images_dir`.

Generation:
- **SDXL without references:** the existing txt2img workflow with the given settings.
- **SDXL with references:** check `ip_adapter_available()` first. If it is false or raises, return **409** with a message that mentions IP-Adapter. Upload each reference file to ComfyUI with `upload_image()`; an upload failure returns 502. Then render with a new combined-reference workflow (below).
- **Flux:** the existing Flux workflow. The lab's `cfg` is passed as Flux guidance (`flux_guidance`). The sampler and scheduler are used exactly as given: the story route's rewrite of `dpmpp_2m`/`dpmpp_2m_sde` and `normal`/`karras` to `euler`/`simple` must not apply to lab runs. Add an opt-in keyword such as `exact_sampling=True` to `ComfyUIClient.generate_image` (default keeps current behavior) or submit the Flux workflow directly.
- Runs inside `app.state.vram_manager.run_image_job(...)` (VRAM handoff). `VRAMBusyError` → 409. ComfyUI connection errors → 503; other ComfyUI errors → 502.
- Progress: uses the existing `app.state.image_progress` tracker and `GET /api/images/progress`. Call `begin` with values that do not collide with a real message (for example `story_id=0, message_id=0`), set stages `unloading` → `rendering` (with `total_steps=steps`), pass `progress_callback` when `generate_image` supports it, and always `finish` in `finally`. If another image job holds the tracker, return 409.
- Saves the output as `lab_<hex>.png` under `images_dir`.
- Records the run in `image_lab_runs` (below).
- Does not call Ollama `chat`, and does not create or modify any story, message, or character rows.

Response 200:
```json
{
  "id": 1,
  "filename": "lab_<hex>.png",
  "url": "/api/images/lab_<hex>.png",
  "engine": "sdxl",
  "prompt": "...",
  "negative_prompt": "...",
  "width": 768,
  "height": 768,
  "steps": 20,
  "cfg": 7.0,
  "sampler": "euler",
  "scheduler": "normal",
  "seed": 123456,
  "reference_images": ["lab_ref_<hex>.png"],
  "reference_weight": 0.55,
  "elapsed_seconds": 12.3,
  "created_at": "..."
}
```
`prompt` is the text actually sent (trimmed). `reference_images` lists the lab filenames in the order given.

### Combined reference workflow (SDXL)
Add `ComfyUIClient.build_lab_reference_workflow(positive_prompt, negative_prompt, checkpoint, reference_images, width, height, steps, cfg, seed, sampler_name, scheduler, reference_weight=0.55)`:
- Starts from `build_txt2img_workflow` with the given settings.
- Adds one `IPAdapterUnifiedLoader` (preset `"PLUS (high strength)"`, same as the story workflow).
- Loads each reference with `LoadImage`. With more than one reference, combines them into a single batch with chained `ImageBatch` nodes.
- Applies **one** `IPAdapterAdvanced` whose `image` is that single image or batch, with `weight = reference_weight`, and **no** `attn_mask`. No `SolidMask`, `FeatherMask`, or `MaskComposite` nodes, and no per-character slices.
- `generate_image` uses this workflow when SDXL references are supplied with an opt-in keyword such as `reference_mode="combined"`. Without it, `reference_images` keeps the existing per-character masked behavior used by story scenes.

### History
New SQLite table, created with `CREATE TABLE IF NOT EXISTS` next to the other tables in `app/storage/sqlite.py`:
```sql
CREATE TABLE IF NOT EXISTS image_lab_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    engine TEXT NOT NULL,
    prompt TEXT NOT NULL,
    negative_prompt TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    steps INTEGER NOT NULL,
    cfg REAL NOT NULL,
    sampler TEXT NOT NULL,
    scheduler TEXT NOT NULL,
    seed INTEGER NOT NULL,
    reference_images TEXT NOT NULL,   -- JSON list
    reference_weight REAL NOT NULL,
    elapsed_seconds REAL NOT NULL,
    created_at TEXT NOT NULL
);
```
- `GET /api/image-lab/history` → `{"runs": [...]}`, newest first (highest `id` first), at most 50 runs. Each run has the same fields as the generate response.
- `DELETE /api/image-lab/history/{id}` → 200 `{"deleted": true}`; unknown id → 404. Deleting a history row does not delete image files.

## UI (`app/static/index.html`, `app.js`, `styles.css`)
Mobile-first panel, opened from an **Image Lab** button in the sidebar actions next to **Player Profile**.
- `#image-lab-button` opens `#image-lab-panel`; `#image-lab-close-button` closes it.
- `#image-lab-engine-select` lists the engines from `GET /api/image-lab/engines`, marks unavailable engines, and starts on `default_engine`. Changing engine refills the settings fields with that engine's defaults.
- `#image-lab-prompt` and `#image-lab-negative-prompt` textareas.
- Settings inputs `#image-lab-width`, `#image-lab-height`, `#image-lab-steps`, `#image-lab-cfg`, `#image-lab-sampler`, `#image-lab-scheduler`, prefilled from the selected engine's defaults. Label the CFG field as guidance when Flux is selected.
- Seed: `#image-lab-seed` input plus `#image-lab-random-seed` checkbox (checked by default; when checked the seed is omitted so the server picks one). After a run, show the returned seed. Each history item has a "Reuse seed" control that copies that run's seed into the field and unchecks random.
- References: `#image-lab-references` section with `#image-lab-reference-input` (`multiple`, `accept="image/png,image/jpeg,image/webp"`), `#image-lab-reference-list` of thumbnails each with a remove button, and `#image-lab-reference-weight`. The section is hidden (and its inputs disabled) when the selected engine has `supports_references: false`. Uploads go to `POST /api/image-lab/references` as a raw body or JSON base64.
- `#image-lab-generate-button` posts to `POST /api/image-lab/generate`, is disabled while running, and `#image-lab-progress` shows the live percent from `GET /api/images/progress`.
- Result: `#image-lab-result` with `#image-lab-result-image` (click opens the existing `#image-lightbox`) and `#image-lab-result-settings` listing the exact returned settings.
- History: `#image-lab-history` lists recent runs (thumbnail, engine, prompt excerpt, seed). Selecting a run loads its settings, prompt, negative prompt, engine, seed, and references back into the form. Each item can be deleted.
- Errors (422/409/503) are shown in the panel. Keep the existing rule of no `innerHTML`.

JS function names the tests look for: `openImageLab`, `loadImageLabEngines`, `applyImageLabEngineDefaults`, `uploadImageLabReferences`, `generateImageLabImage`, `loadImageLabHistory`, `applyImageLabHistoryRun`, `reuseImageLabSeed`.

## Setup
No new installer work. `scripts/setup.ps1` already installs ComfyUI_IPAdapter_plus and the SDXL IP-Adapter and CLIP vision models, and the Flux models are already set up for the Flux engine.

## Out of scope
- Flux reference methods (Flux Redux, PuLID).
- Changing story scene generation or its prompt builder.
- Multiple reference images per character inside stories (possible follow-up once the lab shows what works).

## Tests
`tests/test_image_lab.py` (stdlib unittest, fake ComfyUI and Ollama clients, temp dirs, no network).
