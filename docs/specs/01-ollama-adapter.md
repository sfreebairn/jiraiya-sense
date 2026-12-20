# Spec 01: Local Ollama Chat Client Adapter (Issue #1)

Milestone 1: Core LAN Server & Local LLM Chat.

This spec is written for a TDD workflow. The failing tests in
`tests/test_ollama_adapter.py` define the expected behavior. Implement the
code below until every test passes. **Do not change the tests** to make them
pass; if a test looks wrong, discuss it first.

## Goal

Let the Jiraiya Sense server talk to the locally running
[Ollama](https://ollama.com/) server (default `http://127.0.0.1:11434`):
list installed models, send a chat and get the reply, and unload a model from
VRAM on demand (needed later for the 11 GB GTX 1080 Ti VRAM handoff).

## Constraints

- No new dependencies. Use `httpx` (already in `requirements.txt`) and the
  Python standard library only.
- Python 3.10+ compatible, runs on Windows.
- Tests must pass offline, with no Ollama running.

## Files to create

- `app/llm/__init__.py` (may be empty or re-export the public names)
- `app/llm/ollama.py`

## Files to change

- `app/main.py` (add the `ollama_client` parameter and two endpoints)

---

## 1. `app/llm/ollama.py`

### Exceptions

```python
class OllamaError(Exception):
    """Ollama answered, but with an error (bad status or bad body)."""


class OllamaConnectionError(OllamaError):
    """Ollama could not be reached (connection refused, timeout, DNS, ...)."""
```

### Class `OllamaClient`

```python
class OllamaClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None: ...
```

- Store `base_url` with any trailing `/` removed, so
  `"http://127.0.0.1:11434/"` and `"http://127.0.0.1:11434"` behave the same.
- `transport` is passed to `httpx.Client(transport=...)`. Tests pass an
  `httpx.MockTransport` here so no real network is used. When it is `None`,
  httpx uses its normal transport.
- Use `timeout` for httpx requests.
- Create the `httpx.Client` per request (with a `with` block) or keep one on
  the instance; either is fine as long as the transport and timeout are used.
- All requests go to the stored `base_url` + path, e.g.
  `f"{self.base_url}/api/tags"`.

### `list_models() -> list[str]`

- Request: `GET {base_url}/api/tags`
- Ollama replies with JSON like:

  ```json
  {"models": [{"name": "llama3:8b", "size": 123}, {"name": "mistral:latest"}]}
  ```

- Return `[m["name"] for m in data.get("models", [])]`. If `models` is
  missing, return `[]`.
- Errors:
  - Network error or timeout (`httpx.TransportError`, which includes
    `httpx.ConnectError` and `httpx.TimeoutException`) -> raise
    `OllamaConnectionError`.
  - Non-2xx HTTP status -> raise `OllamaError`.
  - Body is not valid JSON, or is not a JSON object -> raise `OllamaError`.

### `chat(model: str, messages: list[dict[str, str]], options: dict | None = None) -> str`

- Validate first, before any HTTP request:
  - `model` must be a non-empty string that is not only whitespace,
    otherwise raise `ValueError`.
  - `messages` must be a non-empty list, otherwise raise `ValueError`.
- Request: `POST {base_url}/api/chat` with JSON body:

  ```json
  {"model": "<model>", "messages": [{"role": "user", "content": "..."}], "stream": false}
  ```

  When `options` is not `None`, also include `"options": <options>`.
  When `options` is `None`, do not include the `options` key.
- `stream` must be `false` so Ollama returns one JSON object.
- Ollama replies with JSON like:

  ```json
  {"model": "llama3:8b", "message": {"role": "assistant", "content": "Hello!"}, "done": true}
  ```

- Return `data["message"]["content"]`.
- Errors:
  - Network error or timeout (`httpx.TransportError`) -> raise
    `OllamaConnectionError`.
  - Non-2xx HTTP status -> raise `OllamaError`.
  - Body is not valid JSON, or `message`/`content` is missing, or
    `content` is not a string -> raise `OllamaError`.

### `unload_model(model: str) -> None`

- Request: **`POST {base_url}/api/generate`** with JSON body:

  ```json
  {"model": "<model>", "keep_alive": 0}
  ```

- `keep_alive: 0` tells Ollama to unload the model right away and free VRAM.
- Return `None` on success.
- Errors (same mapping as the other methods):
  - Network error or timeout -> raise `OllamaConnectionError`.
  - Non-2xx HTTP status -> raise `OllamaError`.

---

## 2. FastAPI integration in `app/main.py`

### App factory

Change the signature to:

```python
def create_app(
    settings: Settings | None = None,
    ollama_client: OllamaClient | None = None,
) -> FastAPI: ...
```

- `settings` keeps its current behavior (falls back to `load_settings()`),
  so the baseline tests keep passing.
- If `ollama_client` is `None`, create
  `OllamaClient(settings.ollama_base_url)` (use the resolved settings).
- Store the client on the app, e.g. `app.state.ollama_client`, and use it in
  the endpoints. Tests inject a fake client this way.
- The module-level `app = create_app()` must keep working.

### `GET /api/models`

- Calls `ollama_client.list_models()`.
- Success: **200**

  ```json
  {"models": ["llama3:8b", "mistral:latest"], "default_model": "<settings.ollama_model>"}
  ```

- `OllamaConnectionError` -> **503** with `{"detail": "<message>"}`
- Any other `OllamaError` -> **502** with `{"detail": "<message>"}`

### `POST /api/chat`

Request JSON body:

```json
{
  "messages": [{"role": "user", "content": "Hello"}],
  "model": "optional model name",
  "options": {"temperature": 0.8}
}
```

- `messages`: required list of `{"role": str, "content": str}`. Missing
  `messages`, or an empty list, -> **422** (FastAPI/Pydantic validation with
  `min_length=1` works well here).
- `model`: optional string.
- `options`: optional object, passed through to `OllamaClient.chat`.

Model selection:

1. Use the request's `model` if it is provided and not blank.
2. Otherwise use `settings.ollama_model`.
3. If neither is set (both missing or blank), return **400** with a clear
   `{"detail": ...}` message, e.g.
   `"No model specified. Set 'model' in the request or OLLAMA_MODEL."`

Call `ollama_client.chat(model=used_model, messages=messages, options=options)`.

Responses:

- Success: **200** `{"model": "<used_model>", "reply": "<reply_text>"}`
- `OllamaConnectionError` -> **503** `{"detail": "<message>"}`
- Any other `OllamaError` -> **502** `{"detail": "<message>"}`

Tip: catch `OllamaConnectionError` **before** `OllamaError`, because
`OllamaConnectionError` is a subclass of `OllamaError`.

Use synchronous (`def`) endpoint functions; `OllamaClient` uses the sync
`httpx.Client`, and FastAPI runs sync endpoints in a thread pool.

---

## 3. Acceptance

Run from the project folder:

```bat
cd jiraiya-sense
.venv\Scripts\python -m unittest discover -s tests -v
```

Done when all tests pass, including the 8 baseline tests in
`tests/test_baseline.py`, with no changes to the test files.
