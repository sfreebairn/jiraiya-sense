"""Tests for the local Ollama chat client adapter (spec: docs/specs/01-ollama-adapter.md).

Stdlib unittest only; httpx.MockTransport keeps every test offline, so no
Ollama server is needed. Imports of ``app.llm.ollama`` happen inside the tests
so that, before the adapter exists, each new test fails on its own while the
baseline tests still run.
"""

from __future__ import annotations

import importlib
import json
import unittest
from types import ModuleType
from typing import Any, Callable

import httpx
from fastapi.testclient import TestClient

from app.config import Settings

BASE_URL = "http://127.0.0.1:11434"


def load_ollama() -> ModuleType:
    """Import the adapter module under test (implemented in Issue #1)."""
    return importlib.import_module("app.llm.ollama")


class RecordingTransport:
    """httpx.MockTransport that records requests and returns canned responses."""

    def __init__(
        self,
        handler: Callable[[httpx.Request], httpx.Response] | None = None,
        *,
        json_body: Any = None,
        status_code: int = 200,
        text: str | None = None,
    ) -> None:
        self.requests: list[httpx.Request] = []
        self._handler = handler
        self._json_body = json_body
        self._status_code = status_code
        self._text = text

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self._handler is not None:
            return self._handler(request)
        if self._text is not None:
            return httpx.Response(self._status_code, text=self._text)
        return httpx.Response(self._status_code, json=self._json_body)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    @property
    def last(self) -> httpx.Request:
        return self.requests[-1]

    @staticmethod
    def body(request: httpx.Request) -> Any:
        return json.loads(request.content.decode("utf-8"))


def raising_handler(exc: Exception) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    return handler


class OllamaClientTests(unittest.TestCase):
    def make_client(self, recorder: RecordingTransport, base_url: str = BASE_URL):
        ollama = load_ollama()
        return ollama.OllamaClient(base_url, transport=recorder.transport)

    # -- exceptions -----------------------------------------------------

    def test_connection_error_is_an_ollama_error(self) -> None:
        ollama = load_ollama()
        self.assertTrue(issubclass(ollama.OllamaError, Exception))
        self.assertTrue(issubclass(ollama.OllamaConnectionError, ollama.OllamaError))

    # -- list_models ----------------------------------------------------

    def test_list_models_returns_model_names(self) -> None:
        recorder = RecordingTransport(
            json_body={
                "models": [
                    {"name": "llama3:8b", "size": 4661224676},
                    {"name": "mistral:latest", "size": 4113301824},
                ]
            }
        )
        client = self.make_client(recorder, base_url=BASE_URL + "/")

        self.assertEqual(client.list_models(), ["llama3:8b", "mistral:latest"])
        self.assertEqual(recorder.last.method, "GET")
        self.assertEqual(str(recorder.last.url), BASE_URL + "/api/tags")

    def test_list_models_returns_empty_list_when_no_models_key(self) -> None:
        client = self.make_client(RecordingTransport(json_body={}))
        self.assertEqual(client.list_models(), [])

    def test_list_models_raises_connection_error_when_unreachable(self) -> None:
        ollama = load_ollama()
        recorder = RecordingTransport(
            raising_handler(httpx.ConnectError("connection refused"))
        )
        client = self.make_client(recorder)
        with self.assertRaises(ollama.OllamaConnectionError):
            client.list_models()

    def test_list_models_raises_connection_error_on_timeout(self) -> None:
        ollama = load_ollama()
        recorder = RecordingTransport(raising_handler(httpx.ReadTimeout("timed out")))
        client = self.make_client(recorder)
        with self.assertRaises(ollama.OllamaConnectionError):
            client.list_models()

    def test_list_models_raises_ollama_error_on_http_500(self) -> None:
        ollama = load_ollama()
        client = self.make_client(
            RecordingTransport(json_body={"error": "boom"}, status_code=500)
        )
        with self.assertRaises(ollama.OllamaError) as ctx:
            client.list_models()
        self.assertNotIsInstance(ctx.exception, ollama.OllamaConnectionError)

    def test_list_models_raises_ollama_error_on_malformed_json(self) -> None:
        ollama = load_ollama()
        client = self.make_client(RecordingTransport(text="<html>not json</html>"))
        with self.assertRaises(ollama.OllamaError):
            client.list_models()

    # -- chat -----------------------------------------------------------

    def test_chat_posts_non_streaming_payload_and_returns_reply(self) -> None:
        recorder = RecordingTransport(
            json_body={
                "model": "llama3:8b",
                "message": {"role": "assistant", "content": "The tavern is quiet."},
                "done": True,
            }
        )
        client = self.make_client(recorder)
        messages = [{"role": "user", "content": "Describe the tavern."}]

        reply = client.chat("llama3:8b", messages)

        self.assertEqual(reply, "The tavern is quiet.")
        self.assertEqual(recorder.last.method, "POST")
        self.assertEqual(str(recorder.last.url), BASE_URL + "/api/chat")
        self.assertEqual(
            recorder.body(recorder.last),
            {"model": "llama3:8b", "messages": messages, "stream": False},
        )

    def test_chat_forwards_options_when_provided(self) -> None:
        recorder = RecordingTransport(
            json_body={"message": {"role": "assistant", "content": "Aye."}}
        )
        client = self.make_client(recorder)
        options = {"temperature": 0.7, "top_p": 0.9}

        reply = client.chat(
            "llama3:8b", [{"role": "user", "content": "Ready?"}], options=options
        )

        self.assertEqual(reply, "Aye.")
        self.assertEqual(recorder.body(recorder.last)["options"], options)

    def test_chat_sends_format_when_provided(self) -> None:
        recorder = RecordingTransport(
            json_body={"message": {"role": "assistant", "content": "{}"}}
        )
        client = self.make_client(recorder)
        messages = [{"role": "user", "content": "Summarize."}]

        reply = client.chat("llama3:8b", messages, format="json")

        self.assertEqual(reply, "{}")
        self.assertEqual(str(recorder.last.url), BASE_URL + "/api/chat")
        self.assertEqual(
            recorder.body(recorder.last),
            {
                "model": "llama3:8b",
                "messages": messages,
                "stream": False,
                "format": "json",
            },
        )

    def test_chat_sends_format_schema_dict_when_provided(self) -> None:
        recorder = RecordingTransport(
            json_body={"message": {"role": "assistant", "content": "{}"}}
        )
        client = self.make_client(recorder)
        schema = {"type": "object", "properties": {"story_memory": {"type": "string"}}}

        client.chat(
            "llama3:8b",
            [{"role": "user", "content": "Summarize."}],
            options={"temperature": 0.2},
            format=schema,
        )

        body = recorder.body(recorder.last)
        self.assertEqual(body["format"], schema)
        self.assertEqual(body["options"], {"temperature": 0.2})

    def test_chat_omits_format_when_not_provided(self) -> None:
        recorder = RecordingTransport(
            json_body={"message": {"role": "assistant", "content": "Aye."}}
        )
        client = self.make_client(recorder)
        messages = [{"role": "user", "content": "Ready?"}]

        client.chat("llama3:8b", messages)
        self.assertNotIn("format", recorder.body(recorder.last))

        client.chat("llama3:8b", messages, format=None)
        self.assertEqual(
            recorder.body(recorder.last),
            {"model": "llama3:8b", "messages": messages, "stream": False},
        )

    def test_chat_raises_value_error_for_blank_model(self) -> None:
        recorder = RecordingTransport(json_body={})
        client = self.make_client(recorder)
        for model in ("", "   "):
            with self.subTest(model=model):
                with self.assertRaises(ValueError):
                    client.chat(model, [{"role": "user", "content": "Hi"}])
        self.assertEqual(recorder.requests, [])

    def test_chat_raises_value_error_for_empty_messages(self) -> None:
        recorder = RecordingTransport(json_body={})
        client = self.make_client(recorder)
        with self.assertRaises(ValueError):
            client.chat("llama3:8b", [])
        self.assertEqual(recorder.requests, [])

    def test_chat_raises_connection_error_when_unreachable(self) -> None:
        ollama = load_ollama()
        recorder = RecordingTransport(
            raising_handler(httpx.ConnectError("connection refused"))
        )
        client = self.make_client(recorder)
        with self.assertRaises(ollama.OllamaConnectionError):
            client.chat("llama3:8b", [{"role": "user", "content": "Hi"}])

    def test_chat_raises_ollama_error_on_http_error(self) -> None:
        ollama = load_ollama()
        client = self.make_client(
            RecordingTransport(json_body={"error": "model not found"}, status_code=404)
        )
        with self.assertRaises(ollama.OllamaError) as ctx:
            client.chat("missing:latest", [{"role": "user", "content": "Hi"}])
        self.assertNotIsInstance(ctx.exception, ollama.OllamaConnectionError)

    def test_chat_raises_ollama_error_when_content_missing(self) -> None:
        ollama = load_ollama()
        client = self.make_client(RecordingTransport(json_body={"done": True}))
        with self.assertRaises(ollama.OllamaError):
            client.chat("llama3:8b", [{"role": "user", "content": "Hi"}])

    # -- unload_model ---------------------------------------------------

    def test_unload_model_sends_keep_alive_zero_to_generate(self) -> None:
        recorder = RecordingTransport(json_body={"model": "llama3:8b", "done": True})
        client = self.make_client(recorder)

        result = client.unload_model("llama3:8b")

        self.assertIsNone(result)
        self.assertEqual(recorder.last.method, "POST")
        self.assertEqual(str(recorder.last.url), BASE_URL + "/api/generate")
        self.assertEqual(
            recorder.body(recorder.last), {"model": "llama3:8b", "keep_alive": 0}
        )

    def test_unload_model_raises_connection_error_when_unreachable(self) -> None:
        ollama = load_ollama()
        recorder = RecordingTransport(
            raising_handler(httpx.ConnectError("connection refused"))
        )
        client = self.make_client(recorder)
        with self.assertRaises(ollama.OllamaConnectionError):
            client.unload_model("llama3:8b")


class FakeOllamaClient:
    """Stand-in for OllamaClient used to test the FastAPI endpoints."""

    def __init__(
        self,
        *,
        models: list[str] | None = None,
        reply: str = "Hello, traveler.",
        error: Exception | None = None,
    ) -> None:
        self.models = models if models is not None else []
        self.reply = reply
        self.error = error
        self.chat_calls: list[dict[str, Any]] = []

    def list_models(self) -> list[str]:
        if self.error is not None:
            raise self.error
        return list(self.models)

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: dict | None = None,
    ) -> str:
        self.chat_calls.append(
            {"model": model, "messages": messages, "options": options}
        )
        if self.error is not None:
            raise self.error
        return self.reply


class OllamaApiEndpointTests(unittest.TestCase):
    def make_client(
        self, fake: FakeOllamaClient, default_model: str = "llama3:8b"
    ) -> TestClient:
        from app.main import create_app

        settings = Settings(ollama_model=default_model)
        app = create_app(settings=settings, ollama_client=fake)
        return TestClient(app)

    def connection_error(self) -> Exception:
        return load_ollama().OllamaConnectionError("Could not connect to Ollama")

    def ollama_error(self) -> Exception:
        return load_ollama().OllamaError("Ollama returned HTTP 500")

    # -- GET /api/models ------------------------------------------------

    def test_get_models_returns_installed_models_and_default(self) -> None:
        fake = FakeOllamaClient(models=["llama3:8b", "mistral:latest"])
        response = self.make_client(fake).get("/api/models")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"models": ["llama3:8b", "mistral:latest"], "default_model": "llama3:8b"},
        )

    def test_get_models_returns_503_when_ollama_unreachable(self) -> None:
        fake = FakeOllamaClient(error=self.connection_error())
        response = self.make_client(fake).get("/api/models")

        self.assertEqual(response.status_code, 503)
        self.assertIn("detail", response.json())

    def test_get_models_returns_502_on_ollama_error(self) -> None:
        fake = FakeOllamaClient(error=self.ollama_error())
        response = self.make_client(fake).get("/api/models")

        self.assertEqual(response.status_code, 502)
        self.assertIn("detail", response.json())

    # -- POST /api/chat -------------------------------------------------

    def test_post_chat_returns_reply_and_model(self) -> None:
        fake = FakeOllamaClient(reply="Welcome to the inn.")
        messages = [{"role": "user", "content": "Hello"}]

        response = self.make_client(fake).post(
            "/api/chat", json={"messages": messages, "model": "mistral:latest"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(), {"model": "mistral:latest", "reply": "Welcome to the inn."}
        )
        self.assertEqual(len(fake.chat_calls), 1)
        self.assertEqual(fake.chat_calls[0]["model"], "mistral:latest")
        self.assertEqual(fake.chat_calls[0]["messages"], messages)

    def test_post_chat_forwards_options(self) -> None:
        fake = FakeOllamaClient()
        options = {"temperature": 0.5}

        response = self.make_client(fake).post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "Hello"}],
                "model": "llama3:8b",
                "options": options,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(fake.chat_calls[0]["options"], options)

    def test_post_chat_falls_back_to_settings_model(self) -> None:
        fake = FakeOllamaClient()

        response = self.make_client(fake, default_model="llama3:8b").post(
            "/api/chat", json={"messages": [{"role": "user", "content": "Hello"}]}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["model"], "llama3:8b")
        self.assertEqual(fake.chat_calls[0]["model"], "llama3:8b")

    def test_post_chat_returns_400_when_no_model_available(self) -> None:
        fake = FakeOllamaClient()

        response = self.make_client(fake, default_model="").post(
            "/api/chat", json={"messages": [{"role": "user", "content": "Hello"}]}
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("detail", response.json())
        self.assertEqual(fake.chat_calls, [])

    def test_post_chat_returns_422_when_messages_empty(self) -> None:
        fake = FakeOllamaClient()

        response = self.make_client(fake).post(
            "/api/chat", json={"messages": [], "model": "llama3:8b"}
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(fake.chat_calls, [])

    def test_post_chat_returns_422_when_messages_missing(self) -> None:
        fake = FakeOllamaClient()

        response = self.make_client(fake).post(
            "/api/chat", json={"model": "llama3:8b"}
        )

        self.assertEqual(response.status_code, 422)

    def test_post_chat_returns_503_when_ollama_unreachable(self) -> None:
        fake = FakeOllamaClient(error=self.connection_error())

        response = self.make_client(fake).post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "Hello"}], "model": "llama3:8b"},
        )

        self.assertEqual(response.status_code, 503)
        self.assertIn("detail", response.json())

    def test_post_chat_returns_502_on_ollama_error(self) -> None:
        fake = FakeOllamaClient(error=self.ollama_error())

        response = self.make_client(fake).post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "Hello"}], "model": "llama3:8b"},
        )

        self.assertEqual(response.status_code, 502)
        self.assertIn("detail", response.json())


class DefaultClientWiringTests(unittest.TestCase):
    def test_create_app_builds_default_client_from_settings(self) -> None:
        ollama = load_ollama()
        from app.main import create_app

        app = create_app(settings=Settings())
        self.assertIsInstance(app.state.ollama_client, ollama.OllamaClient)


class OllamaErrorDetailTests(unittest.TestCase):
    """Non-2xx Ollama responses should surface Ollama's own error text."""

    CUDA_ERROR = (
        "llama-server process has terminated: exit status 0xc0000409: "
        "CUDA error: too many resources requested for launch"
    )

    def make_client(self, recorder: RecordingTransport):
        ollama = load_ollama()
        return ollama.OllamaClient(BASE_URL, transport=recorder.transport)

    def test_chat_includes_ollama_error_detail_in_message(self) -> None:
        ollama = load_ollama()
        client = self.make_client(
            RecordingTransport(json_body={"error": self.CUDA_ERROR}, status_code=500)
        )
        with self.assertRaises(ollama.OllamaError) as ctx:
            client.chat("llama3:8b", [{"role": "user", "content": "Hi"}])
        self.assertEqual(
            str(ctx.exception), f"Ollama returned HTTP 500: {self.CUDA_ERROR}"
        )

    def test_post_chat_502_detail_includes_ollama_error_detail(self) -> None:
        from app.main import create_app

        client = self.make_client(
            RecordingTransport(json_body={"error": self.CUDA_ERROR}, status_code=500)
        )
        app = create_app(settings=Settings(), ollama_client=client)
        response = TestClient(app).post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "Hi"}], "model": "llama3:8b"},
        )
        self.assertEqual(response.status_code, 502)
        self.assertEqual(
            response.json()["detail"], f"Ollama returned HTTP 500: {self.CUDA_ERROR}"
        )

    def test_list_models_and_unload_include_ollama_error_detail(self) -> None:
        ollama = load_ollama()
        for method in ("list_models", "unload_model"):
            with self.subTest(method=method):
                client = self.make_client(
                    RecordingTransport(json_body={"error": "boom"}, status_code=500)
                )
                with self.assertRaises(ollama.OllamaError) as ctx:
                    if method == "list_models":
                        client.list_models()
                    else:
                        client.unload_model("llama3:8b")
                self.assertEqual(str(ctx.exception), "Ollama returned HTTP 500: boom")

    def test_chat_falls_back_to_status_code_without_error_detail(self) -> None:
        ollama = load_ollama()
        cases = {
            "non-json": {"text": "<html>Bad Gateway</html>"},
            "empty": {"text": ""},
            "json without error": {"json_body": {"message": "nope"}},
            "blank error": {"json_body": {"error": "   "}},
            "non-string error": {"json_body": {"error": {"code": 1}}},
        }
        for label, kwargs in cases.items():
            with self.subTest(case=label):
                client = self.make_client(RecordingTransport(status_code=502, **kwargs))
                with self.assertRaises(ollama.OllamaError) as ctx:
                    client.chat("llama3:8b", [{"role": "user", "content": "Hi"}])
                self.assertNotIsInstance(ctx.exception, ollama.OllamaConnectionError)
                self.assertEqual(str(ctx.exception), "Ollama returned HTTP 502")

    def test_post_chat_502_detail_without_error_detail_keeps_status_code(self) -> None:
        from app.main import create_app

        client = self.make_client(RecordingTransport(status_code=500, text=""))
        app = create_app(settings=Settings(), ollama_client=client)
        response = TestClient(app).post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "Hi"}], "model": "llama3:8b"},
        )
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["detail"], "Ollama returned HTTP 500")


if __name__ == "__main__":
    unittest.main()
