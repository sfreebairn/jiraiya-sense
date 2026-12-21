# Spec 12: Character Reference Portraits + Global Player Character

Covers **Issue #25** (character reference portraits and IP-Adapter consistency) and
**Issue #27** (global player character copied into new stories).

Tests: `tests/test_portraits_and_player_profile.py`

Constraints
- No new pip dependencies. `python-multipart` and Pillow are **not** installed, so uploads use a raw request body (not multipart form data).
- All existing tests must keep passing. In particular, the character JSON keeps exactly these keys: `id, story_id, name, appearance, notes, reference_image_path, created_at` (do **not** add a `role` key to character responses). The image-serving route keeps serving `.png` files as `image/png`.
- Existing API tests inject a `FakeComfyClient` that only has `health`, `list_checkpoints`, `generate_image` and `free_memory`. Scene generation must keep working with such clients (treat missing IP-Adapter support as "not available").
- Everything runs locally on Windows, GTX 1080 Ti (11 GB VRAM).

---

## Part A - Character reference portraits (Issue #25)

### A1. Storage
- `characters.reference_image_path` already exists. Store the **bare filename** (for example `portrait_s1_c2_ab12cd34.png`) of a file inside `settings.images_dir` (`data/images/`).
- Portrait filenames must match the existing safe pattern `^[A-Za-z0-9][A-Za-z0-9._-]*\.png$`.

### A2. Generate a portrait
`POST /api/stories/{story_id}/characters/{character_id}/portrait` (no body required)

1. 404 if the story does not exist or the character is not in that story (reuse `require_character_in_story`).
2. Build a positive prompt without calling Ollama:
   - subject = the character's `appearance` if non-blank; otherwise `name`, `role` (if any, see B1), and `notes` joined with ", " (skip blank parts).
   - prompt = the story's visual style prefix (`style_prompt_prefix(story.style)`) + `"character portrait, head and shoulders, "` + subject.
   - negative prompt = the existing default negative prompt.
3. Render with ComfyUI through the existing VRAM handoff: `app.state.vram_manager.run_image_job(ollama_client, model, job, comfyui_client=...)` where `job` calls `comfyui_client.generate_image(...)`. The model to unload is the story model or the settings model. Errors map like the scene route: VRAM busy -> 409, ComfyUI unreachable -> 503, other ComfyUI errors -> 502.
4. Save the PNG bytes to `images_dir` as `portrait_s{story_id}_c{character_id}_{8 hex}.png`, set `characters.reference_image_path` to that filename.
5. Response 200: `{"character": {...existing character keys...}, "reference_image_url": "/api/images/<filename>"}`.

### A3. Upload a portrait (dependency-free)
`POST /api/stories/{story_id}/characters/{character_id}/portrait/upload`

Accepted request formats (either one):
- **Raw body**: the request body is the image bytes, with `Content-Type` `image/png`, `image/jpeg` or `image/webp`.
- **JSON base64**: `Content-Type: application/json` with body `{"image_base64": "<base64>"}` (a `data:image/...;base64,` prefix is allowed). Invalid base64 -> 400.

Read the body with `await request.body()` (make the route `async`) or `request.json()`; do not use `UploadFile`/`Form`.

Validation (check the bytes, not just the header):
- PNG: starts with `\x89PNG\r\n\x1a\n`; JPEG: starts with `\xff\xd8\xff`; WEBP: `RIFF` at bytes 0-3 and `WEBP` at bytes 8-11.
- Anything else, or an empty body -> **415**.
- Body larger than **10 MiB** (10 * 1024 * 1024 bytes) -> **413**.
- 404 for unknown story/character.

Saving: always save as `.png` so the existing `/api/images/{filename}` route serves it. PNG bytes are written unchanged. JPEG/WEBP bytes are written to a temporary file and converted to PNG with ComfyUI's bundled Python, which ships Pillow (for example `<comfyui dir>\\python_embeded\\python.exe -c "from PIL import Image; ..."`, derived from the configured ComfyUI location; if no converter is available, return 415 with a message telling the user to upload a PNG). Store the filename in `reference_image_path`. Response 200: same shape as A2.

### A4. Remove a portrait
`DELETE /api/stories/{story_id}/characters/{character_id}/portrait`
- Sets `reference_image_path` to NULL on that character row. 404 for unknown story/character.
- **Never delete the image file if it is still referenced** by the global player profile or by any other character row (copies share the file). Deleting an unreferenced file is optional.
- Response 200: `{"character": {...}}` with `reference_image_path: null`.

### A5. Serving
Portraits are served by the existing `GET /api/images/{filename}` route.

### A6. Frontend - Memory & Cast character cards
For each character card in `#character-list`:
- When `reference_image_path` is set, show a thumbnail `<img class="character-portrait" src="/api/images/<filename>">` (or the value itself if it starts with `/`). Clicking it opens the existing lightbox (`#image-lightbox`).
- Controls: **Generate portrait** (`character-generate-portrait-button`), **Upload photo** (`character-upload-portrait-button`, opens a hidden `<input type="file" accept="image/png,image/jpeg,image/webp">`), and **Remove** (`character-remove-portrait-button`, shown when a portrait exists).
- Upload sends the file as a raw body with the file's `Content-Type` (for example `fetch(url, {method: "POST", headers: {"Content-Type": file.type}, body: file})`).
- After each action, refresh the character list. Show errors in the existing error banner.

### A7. IP-Adapter scene workflow with graceful fallback
New `ComfyUIClient` methods:
- `ip_adapter_available() -> bool`: `GET /object_info` (or `/object_info/IPAdapterUnifiedLoader` and `/object_info/IPAdapterAdvanced`) and return True only when both `IPAdapterUnifiedLoader` and `IPAdapterAdvanced` exist (standard `ComfyUI_IPAdapter_plus` nodes). Any error, non-2xx, or invalid JSON -> False (never raise).
- `upload_image(path) -> str`: `POST /upload/image` as multipart (`files={"image": ...}`, `data={"overwrite": "true"}`), returns the uploaded `name` (prefix with `subfolder/` when subfolder is non-empty).
- `build_ipadapter_workflow(positive_prompt, negative_prompt, checkpoint, reference_images, width=..., height=..., steps=..., cfg=..., seed=None, sampler_name=..., scheduler=...) -> dict`: start from `build_txt2img_workflow`, add
  - `"10"`: `IPAdapterUnifiedLoader` with `{"model": ["1", 0], "preset": "PLUS (high strength)"}`
  - for each reference image i (1-based): a `LoadImage` node (`{"image": <uploaded name>}`) and an `IPAdapterAdvanced` node whose `model` is the loader output (first) or the previous `IPAdapterAdvanced` output (chained), `ipadapter` is `["10", 1]`, `image` is its `LoadImage`, with `weight` about 0.7, `weight_type` `"linear"`, `combine_embeds` `"concat"`, `start_at` 0, `end_at` 1, `embeds_scaling` `"V only"`.
  - `KSampler` (`"5"`) `model` input = the last `IPAdapterAdvanced` output.
  - Node ids for the extra nodes must not collide with 1-7.
- `generate_image(..., reference_images=None)`: when `reference_images` is a non-empty list of uploaded names, submit the IP-Adapter workflow instead of the plain one.

Scene generation (`POST /api/stories/{story_id}/messages/{message_id}/image`):
1. Select active scene characters with the existing `scene_cast_characters(characters, target_message, recent_messages)`.
2. Keep those whose `reference_image_path` names an existing file in `images_dir`.
3. If there is at least one and the ComfyUI client reports IP-Adapter available, upload each portrait and call `generate_image(..., reference_images=[uploaded names])`, all inside the existing `run_image_job`.
4. **Fallback** to the existing text-only call (no `reference_images`) when: no active scene character has a portrait, IP-Adapter is not available, the client has no IP-Adapter methods, or the availability check / upload raises. Log a warning on errors. Generation must still succeed (200).

### A8. Installer (`scripts/setup.ps1`)
- PowerShell 5.1 compatible and idempotent.
- New optional switch `-SkipIpAdapter`. Also skip when `-SkipComfyUI` is set or ComfyUI is not installed.
- Install `ComfyUI_IPAdapter_plus` into `<ComfyUI>\ComfyUI\custom_nodes\ComfyUI_IPAdapter_plus` (git clone, `git pull` if present, or download the GitHub zip `https://github.com/cubiq/ComfyUI_IPAdapter_plus/archive/refs/heads/main.zip` and extract).
- Download `ip-adapter-plus_sdxl_vit-h.safetensors` into `<ComfyUI>\ComfyUI\models\ipadapter\` from `https://huggingface.co/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors`.
- Download the CLIP vision encoder into `<ComfyUI>\ComfyUI\models\clip_vision\CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` from `https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors`.
- Use the existing `Save-RemoteFile` (resume-safe `.part` downloads); skip files that already exist; create missing folders.
- IP-Adapter PLUS adds roughly 1 GB of VRAM on top of SDXL, which fits the 11 GB GTX 1080 Ti at the current 768x768 default. Mention restarting ComfyUI after install.

---

## Part B - Global Player Character (Issue #27)

### B1. Storage
New table (created with `CREATE TABLE IF NOT EXISTS`):
```sql
CREATE TABLE IF NOT EXISTS player_profile (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    name TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT 'Player',
    appearance TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    reference_image_path TEXT,
    updated_at TEXT NOT NULL
);
```
Story characters have no `role` column and character JSON must not gain a `role` key. Store the role on story copies in a new nullable column `characters.role` only if it is **not** exposed in character JSON; otherwise keep the role only in `player_profile`. Simplest compliant approach: add `characters.role TEXT NOT NULL DEFAULT ''` via migration, keep it out of the `Character` dataclass / JSON, and use it when building a portrait prompt for that character. Tests only require that the copied `notes` equal the profile `notes`.

Add store methods, for example `get_player_profile()`, `save_player_profile(...)`, `set_player_profile_portrait(path)`.

### B2. API
- `GET /api/player-profile` -> 200 `{"player_profile": {"name": "", "role": "Player", "appearance": "", "notes": "", "reference_image_path": null}}` when nothing is saved, otherwise the saved values. Include `reference_image_url` (`/api/images/<filename>` or null) either inside `player_profile` or beside it.
- `PUT /api/player-profile` with JSON `{"name", "role", "appearance", "notes"}` (all optional strings). Saves and returns the same shape as GET. Omitted fields keep their stored value. A blank `role` is stored as `"Player"`. Strings are stripped.
- `POST /api/player-profile/portrait` -> generates a portrait like A2 from the profile's `appearance` (fallback: `name`, `role`, `notes`), style `photorealistic`, filename `portrait_player_{8 hex}.png`, saves it in `player_profile.reference_image_path`, returns the profile. 400 if name, appearance and notes are all blank.
- `POST /api/player-profile/portrait/upload` -> same formats, validation and status codes as A3.
- `DELETE /api/player-profile/portrait` -> clears `player_profile.reference_image_path` (file kept if any character still references it).

### B3. Copy into new stories
- On `POST /api/stories` and `POST /api/stories/surprise`, after the story is created, if the global player profile `name` is non-blank (after stripping), insert one character into that story copying `name`, `role`, `appearance`, `notes`, and `reference_image_path`.
- If a character with the same name (case-insensitive) was already added from the request or the Surprise me reply, do not add a duplicate.
- If the profile name is blank, add nothing.
- The copy is independent: editing the story character (PATCH) does not change the profile; editing the profile later does not change existing copies; removing a portrait on one copy only clears that row.
- The Surprise me response `characters` list includes the copied player character.

### B4. Frontend - Player Profile
- A **Player Profile** button (`#player-profile-button`) in the header or story sidebar.
- A panel/drawer (`#player-profile-panel`) with inputs for name, role, appearance, notes, a **Save** button, and portrait thumbnail + **Generate portrait**, **Upload photo**, **Remove** controls that call the B2 endpoints. The thumbnail opens the existing lightbox.

---

## Done when
- All tests in `tests/test_portraits_and_player_profile.py` pass and every existing test still passes:
  `.venv\Scripts\python.exe -m unittest discover -s tests`
- `node --check app/static/app.js` passes.
