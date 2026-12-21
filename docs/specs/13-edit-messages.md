# Spec 13: Inline Message Editing with Rollback & Resubmit

Covers Milestone 2: editing user and assistant messages (implemented in PR #30).

Tests: `tests/test_edit_messages.py`

## Behavior
- **Assistant messages (`role == "assistant"`):**
  - `PATCH /api/stories/{story_id}/messages/{message_id}` with `{"content": "..."}` updates the message text in place, bumps `stories.updated_at`, and preserves `image_path`, `image_prompt`, and `image_references`.
  - Blank content returns `400`; unknown story/message returns `404`.
  - UI shows **Edit** → inline textarea with **Save**, **Cancel**, and `Escape` shortcut, preserving scroll position.
- **User messages (`role == "user"`):**
  - `POST /api/stories/{story_id}/messages/{message_id}/edit/stream` validates the story/message (`404` if missing, `400` if not a user message or blank content), builds the LLM prompt strictly from messages with `id < message_id` plus the edited content, frees ComfyUI VRAM, and streams SSE `delta` / `done` / `error` events.
  - Only after a non-empty reply completes does SQLite atomically update `message_id`, delete all messages with `id > message_id`, and append the new assistant reply (`StoryStore.edit_message_and_append_reply`). Errors leave the database untouched.
  - UI labels the submit button **Save & resubmit** and re-enables all `.edit-message-button` controls once streaming ends.
