# Spec 04: Live Streaming Chat Replies (SSE)

Issue: #9 Add live streaming chat replies (SSE)
Milestone 2: Narrative Roleplay Engine

## 1. Goal

Assistant replies in a story appear live, chunk by chunk, on the phone
instead of all at once after the model finishes. Everything stays local and
offline-capable: Ollama on the PC, the phone on the LAN, and no new
third-party dependencies.

## 2. Scope

1. `OllamaClient.chat_stream` in `app/llm/ollama.py`.
2. `POST /api/stories/{story_id}/messages/stream` in `app/main.py`.
3. Live rendering in `app/static/app.js`.

Out of scope: character editor UI (#10), "Surprise me" (#11), regenerating
or editing messages, sampling controls UI.

Do **not** change anything in `tests/`. All 202 existing tests must stay
green, including the existing non-streaming
`POST /api/stories/{story_id}/messages` route, which stays intact.

## 3. `OllamaClient.chat_stream`

```python
def chat_stream(
    self,
    model: str,
    messages: list[dict[str, str]],
    options: dict | None = None,
) -> Iterator[str]:
    ...
```

Behavior:

- Sends `POST {base_url}/api/chat` with the JSON body
  `{"model": model, "messages": messages, "stream": true}`, plus
  `"options": options` only when `options is not None` (same as `chat()`).
- Uses `httpx.Client.stream("POST", ...)` and the existing `self._client()`
  helper, so the injected `transport` (e.g. `httpx.MockTransport`) and
  `timeout` are reused and tests stay offline.
- On `httpx.ConnectError`, `httpx.TimeoutException`, or any other
  `httpx.RequestError` (including errors raised while reading the stream),
  raise `OllamaConnectionError`. Catching `httpx.TransportError` /
  `httpx.RequestError` like the other methods do is fine.
- On a non-2xx HTTP status, read the response body and raise
  `OllamaError` with the same message `chat()` builds via
  `_status_error_message(response)`, e.g.
  `"Ollama returned HTTP 500: model not found"`.
- Otherwise read the response body line by line as NDJSON
  (`response.iter_lines()`). For each line:
  - Ignore blank / whitespace-only lines.
  - Parse the line as JSON. If it is not valid JSON (or not a JSON
    object), raise `OllamaError` (e.g. `"Ollama returned invalid JSON"`).
  - If the object contains a truthy `"error"` key, raise
    `OllamaError` with that error text (`str(chunk["error"])`).
  - Otherwise yield `chunk.get("message", {}).get("content", "")` when it
    is a non-empty string. Empty content (for example the final
    `done: true` chunk) is not yielded.
  - Stop when `chunk.get("done") is True` or when the stream ends.
- Yields chunks in the order Ollama sends them.
- `OllamaError` / `OllamaConnectionError` raised inside the generator must
  propagate to the caller unchanged (do not swallow them).
- Add `import json` (and `from collections.abc import Iterator` if you use
  the annotation) as needed.

## 4. Shared prompt builder

`POST /api/stories/{story_id}/messages` currently builds the Ollama
message list inline: an optional system message from the setup prompt,
Story Memory, characters, and visual style, then prior stored messages in
order, then the new user message.

Extract that logic into a shared helper (for example a nested function
`build_story_messages(store, story, content)` inside `create_app`, or a
module-level function) and use it from **both** the existing route and the
new streaming route, so both send exactly the same messages. The existing
route's behavior and responses must not change.

## 5. `POST /api/stories/{story_id}/messages/stream`

Request body: same as the existing chat route, `StoryMessageRequest`:
`{"content": "...", "model": optional, "options": optional}`.

### 5.1 Validation (before streaming starts)

Do these checks in the route **before** returning the streaming response,
so failures are normal JSON HTTP errors:

1. Story does not exist -> `404` (JSON `{"detail": ...}`).
2. `content` is blank / whitespace-only -> `400`.
3. Resolve the model with the same precedence as the existing route:
   request `model` -> `story.model` -> `settings.ollama_model` (blank
   values are skipped). If none resolves -> `400` with detail
   `"No model specified. Set a model for the story or OLLAMA_MODEL."`.

Build the Ollama message list with the shared helper from section 4.

### 5.2 Response

Return `fastapi.responses.StreamingResponse(generator, media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})`
with HTTP status `200`. The generator may be a normal (sync) generator.

Every SSE event is formatted exactly as:

```text
event: <name>
data: <json>

```

(one blank line after each event; `<json>` is a single line produced by
`json.dumps`).

### 5.3 Events

Iterate `app.state.ollama_client.chat_stream(model=used_model, messages=..., options=request.options)`
and collect the chunks:

- For each non-empty chunk:
  ```text
  event: delta
  data: {"content": "<chunk>"}

  ```
- When the stream finishes, join all chunks into the assistant reply.
  - If the reply is empty or whitespace-only: do **not** write anything to
    SQLite and emit
    ```text
    event: error
    data: {"detail": "Ollama returned an empty reply."}

    ```
  - Otherwise append the user message (`request.content`) and then the
    full assistant reply to `StoryStore`, reload the updated story, and
    emit
    ```text
    event: done
    data: {"story": ..., "model": ..., "user_message": ..., "assistant_message": ...}

    ```
    with the same shapes as the existing non-streaming route's JSON
    response (`_story_json(updated_story)`, `used_model`, and
    `asdict(...)` of each saved message). The assistant message content is
    the joined reply.
- If `OllamaConnectionError` or `OllamaError` is raised while starting or
  iterating the stream (including after some `delta` events were sent):
  - Do **not** persist anything (no orphaned user message).
  - Emit
    ```text
    event: error
    data: {"detail": "<str(exc)>"}

    ```
  - Then end the stream normally (HTTP status stays `200`).

Catch `OllamaConnectionError` before `OllamaError` or simply catch
`OllamaError`, since `OllamaConnectionError` is a subclass of it.

Exactly one terminal event (`done` or `error`) is sent per stream.

## 6. Mobile web UI (`app/static/app.js`)

Update `sendMessage()` (keep the other behavior: ignore empty input,
disable the composer while sending, keep `textContent` rendering):

- Call `POST /api/stories/{story_id}/messages/stream` with
  `fetch(..., {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({content})})`.
- If the response is not OK (validation `400`/`404`, etc.), read the JSON
  body and treat `detail` as the error (same fallback as `request()`).
- Otherwise read the body incrementally with `response.body.getReader()`
  and a `TextDecoder`, buffering text and splitting complete SSE events on
  the blank-line separator (`\n\n`). For each event, read the `event:`
  name and parse the `data:` line as JSON. Handle events split across
  network chunks, and normalize `\r\n` to `\n` if convenient.
- Immediately after sending, render a temporary user bubble with the typed
  text and a temporary assistant bubble showing `"Writing..."`. Keep the
  draft handling described below; the input may be cleared when sending
  starts because the draft is kept in a variable.
- On each `delta`: on the first delta, replace `"Writing..."` with the
  chunk; on later deltas append `delta.content`. Use `textContent`, and
  keep the transcript scrolled to the bottom.
- On `done`: set `state.story = done.story`, append
  `done.user_message` and `done.assistant_message` to `state.messages`,
  remove the temporary bubbles, re-render with `renderMessages()` so the
  new bubbles have working **Rollback here** buttons, clear the input, and
  refresh the story list (`refreshStories()`).
- On `error`, or any HTTP/network failure, or a stream that ends without
  `done` or `error`: remove the temporary in-flight bubbles, show the
  error detail (or a short fallback) in `#error-banner`, restore the
  user's draft text in `#message-input`, and re-enable the composer.
- Always reset `state.sending` and re-enable the composer when finished.
- No external libraries or CDN URLs.

## 7. Tests

`tests/test_streaming_chat.py` (stdlib `unittest`, offline):

- `OllamaClient.chat_stream` with `httpx.MockTransport`.
- The streaming route with `fastapi.testclient.TestClient`, a temporary
  SQLite database, and a fake Ollama client that implements
  `chat_stream`.
- Static checks on `app/static/app.js`.

## 8. Acceptance

```bat
cd C:\Users\Daddy\jiraiya-sense
.venv\Scripts\python -m unittest discover -s tests -v
```

Done when every test passes with no changes to `tests/`.

Manual check: start the server, open `http://<PC-LAN-IP>:8000` on the
phone, send a message, and watch the reply type out live. Then stop Ollama
and send a message: an error should appear and your draft should come back
in the composer.
