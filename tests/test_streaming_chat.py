"""Tests for live streaming chat replies over Server-Sent Events.

Spec: docs/specs/04-streaming-chat-replies.md

Stdlib unittest only. OllamaClient tests use httpx.MockTransport, and the
route tests use tempfile.TemporaryDirectory() databases with a fake Ollama
client, so no network calls are made and the real ``data/`` folder is never
touched.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.ollama import OllamaClient, OllamaConnectionError, OllamaError
from app.main import create_app
from app.storage import StoryStore

BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "default-model:latest"
STORY_MODEL = "story-model:latest"
REQUEST_MODEL = "request-model:latest"

STATIC_DIR = Path(__file__).resolve().parent.parent / "app" / "static"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def ndjson(*objects: Any) -> str:
    return "".join(json.dumps(obj) + "\n" for obj in objects)


def chunk(content: str, done: bool = False) -> dict:
    return {
        "model": "m",
        "message": {"role": "assistant", "content": content},
        "done": done,
    }


class _FailingStream(httpx.SyncByteStream):
    def __init__(self, body: bytes, error: Exception) -> None:
        self._body = body
        self._error = error

    def __iter__(self) -> Iterator[bytes]:
        if self._body:
            yield self._body
        raise self._error


class StreamTransport:
    """httpx.MockTransport returning NDJSON stream bodies and recording calls."""

    def __init__(
        self,
        body: str | bytes = "",
        status_code: int = 200,
        error: Exception | None = None,
        stream_error: Exception | None = None,
    ) -> None:
        self.body = body.encode("utf-8") if isinstance(body, str) else body
        self.status_code = status_code
        self.error = error
        self.stream_error = stream_error
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        if self.stream_error is not None:
            return httpx.Response(
                self.status_code,
                stream=_FailingStream(self.body, self.stream_error),
            )
        return httpx.Response(self.status_code, content=self.body)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    @property
    def last(self) -> httpx.Request:
        return self.requests[-1]

    @staticmethod
    def body_json(request: httpx.Request) -> Any:
        return json.loads(request.content.decode("utf-8"))


def parse_sse(text: str) -> list[tuple[str, Any]]:
    """Parse an SSE body into (event_name, decoded_json_data) pairs."""
    events: list[tuple[str, Any]] = []
    normalized = text.replace("\r\n", "\n")
    for block in normalized.split("\n\n"):
        if not block.strip():
            continue
        name = None
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:"):].lstrip(" "))
        events.append((name, json.loads("\n".join(data_lines))))
    return events


class FakeStreamingOllamaClient:
    """Stand-in for OllamaClient with a scripted chat_stream generator."""

    def __init__(
        self,
        chunks: list[str] | None = None,
        error: Exception | None = None,
        error_after: int | None = None,
    ) -> None:
        self.chunks = chunks if chunks is not None else ["Hello", ", ", "traveler."]
        self.error = error
        self.error_after = error_after
        self.stream_calls: list[dict[str, Any]] = []
        self.chat_calls: list[dict[str, Any]] = []

    def list_models(self) -> list[str]:
        return [DEFAULT_MODEL, STORY_MODEL]

    def chat(self, model, messages, options=None) -> str:
        self.chat_calls.append(
            {"model": model, "messages": [dict(m) for m in messages], "options": options}
        )
        return "".join(self.chunks)

    def chat_stream(self, model, messages, options=None) -> Iterator[str]:
        self.stream_calls.append(
            {"model": model, "messages": [dict(m) for m in messages], "options": options}
        )
        if self.error is not None and self.error_after is None:
            raise self.error
        for index, piece in enumerate(self.chunks):
            if self.error is not None and index == self.error_after:
                raise self.error
            if piece:
                yield piece
        if (
            self.error is not None
            and self.error_after is not None
            and self.error_after >= len(self.chunks)
        ):
            raise self.error


class StreamingRouteTestCase(unittest.TestCase):
    default_model = DEFAULT_MODEL

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "nested" / "jiraiya_sense.db"
        self.store = StoryStore(self.db_path)
        self.fake = FakeStreamingOllamaClient()
        self.rebuild()

    def rebuild(self, fake: FakeStreamingOllamaClient | None = None) -> None:
        if fake is not None:
            self.fake = fake
        settings = Settings(
            ollama_model=self.default_model, db_path=str(self.db_path)
        )
        self.app = create_app(
            settings=settings, ollama_client=self.fake, story_store=self.store
        )
        self.client = TestClient(self.app)

    def create_story(self, title: str = "Rainy Mountain Town", **fields: Any) -> dict:
        response = self.client.post("/api/stories", json={"title": title, **fields})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["story"]

    def stream(self, story_id: int, content: str = "Hello there", **fields: Any):
        return self.client.post(
            f"/api/stories/{story_id}/messages/stream",
            json={"content": content, **fields},
        )

    def messages_in_db(self, story_id: int) -> list[tuple]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            return conn.execute(
                "SELECT role, content FROM messages WHERE story_id = ? ORDER BY id",
                (story_id,),
            ).fetchall()


# ---------------------------------------------------------------------------
# OllamaClient.chat_stream
# ---------------------------------------------------------------------------


class ChatStreamClientTests(unittest.TestCase):
    def make_client(self, transport: StreamTransport, base_url: str = BASE_URL):
        return OllamaClient(base_url, transport=transport.transport)

    def test_chat_stream_method_exists(self) -> None:
        self.assertTrue(callable(getattr(OllamaClient, "chat_stream", None)))

    def test_streams_chunks_in_order(self) -> None:
        transport = StreamTransport(
            ndjson(chunk("The "), chunk("rain "), chunk("fell."), chunk("", done=True))
        )
        client = self.make_client(transport)
        result = client.chat_stream("m:latest", [{"role": "user", "content": "Hi"}])
        self.assertEqual(list(result), ["The ", "rain ", "fell."])

    def test_sends_stream_true_to_api_chat(self) -> None:
        transport = StreamTransport(ndjson(chunk("Hi", done=True)))
        client = self.make_client(transport, base_url=BASE_URL + "/")
        messages = [{"role": "user", "content": "Hello"}]
        list(client.chat_stream("m:latest", messages))
        self.assertEqual(transport.last.method, "POST")
        self.assertEqual(str(transport.last.url), BASE_URL + "/api/chat")
        body = transport.body_json(transport.last)
        self.assertEqual(body["model"], "m:latest")
        self.assertEqual(body["messages"], messages)
        self.assertIs(body["stream"], True)
        self.assertNotIn("options", body)

    def test_passes_options(self) -> None:
        transport = StreamTransport(ndjson(chunk("Hi", done=True)))
        client = self.make_client(transport)
        options = {"temperature": 0.7, "num_ctx": 4096}
        list(
            client.chat_stream(
                "m:latest", [{"role": "user", "content": "Hi"}], options=options
            )
        )
        self.assertEqual(transport.body_json(transport.last)["options"], options)

    def test_ignores_blank_lines_and_empty_content(self) -> None:
        body = (
            "\n"
            + ndjson(chunk(""))
            + "   \n"
            + ndjson(chunk("One"))
            + "\n"
            + ndjson({"message": {"role": "assistant"}})
            + ndjson(chunk("Two"))
            + ndjson(chunk("", done=True))
        )
        client = self.make_client(StreamTransport(body))
        self.assertEqual(
            list(client.chat_stream("m", [{"role": "user", "content": "Hi"}])),
            ["One", "Two"],
        )

    def test_stops_at_done_chunk(self) -> None:
        transport = StreamTransport(
            ndjson(chunk("A"), chunk("B", done=True), chunk("SHOULD NOT APPEAR"))
        )
        client = self.make_client(transport)
        self.assertEqual(
            list(client.chat_stream("m", [{"role": "user", "content": "Hi"}])),
            ["A", "B"],
        )

    def test_stream_ending_without_done_returns_received_chunks(self) -> None:
        client = self.make_client(StreamTransport(ndjson(chunk("A"), chunk("B"))))
        self.assertEqual(
            list(client.chat_stream("m", [{"role": "user", "content": "Hi"}])),
            ["A", "B"],
        )

    def test_http_500_surfaces_json_error_detail(self) -> None:
        transport = StreamTransport(
            json.dumps({"error": "model 'x' not found"}), status_code=500
        )
        client = self.make_client(transport)
        with self.assertRaises(OllamaError) as ctx:
            list(client.chat_stream("x", [{"role": "user", "content": "Hi"}]))
        self.assertNotIsInstance(ctx.exception, OllamaConnectionError)
        self.assertIn("500", str(ctx.exception))
        self.assertIn("model 'x' not found", str(ctx.exception))

    def test_http_404_without_json_raises_ollama_error(self) -> None:
        client = self.make_client(StreamTransport("not found", status_code=404))
        with self.assertRaises(OllamaError) as ctx:
            list(client.chat_stream("x", [{"role": "user", "content": "Hi"}]))
        self.assertIn("404", str(ctx.exception))

    def test_connect_error_raises_connection_error(self) -> None:
        transport = StreamTransport(error=httpx.ConnectError("connection refused"))
        client = self.make_client(transport)
        with self.assertRaises(OllamaConnectionError):
            list(client.chat_stream("m", [{"role": "user", "content": "Hi"}]))

    def test_timeout_raises_connection_error(self) -> None:
        transport = StreamTransport(error=httpx.ReadTimeout("timed out"))
        client = self.make_client(transport)
        with self.assertRaises(OllamaConnectionError):
            list(client.chat_stream("m", [{"role": "user", "content": "Hi"}]))

    def test_read_error_mid_stream_raises_connection_error(self) -> None:
        transport = StreamTransport(
            ndjson(chunk("partial")),
            stream_error=httpx.ReadError("connection dropped"),
        )
        client = self.make_client(transport)
        received: list[str] = []
        with self.assertRaises(OllamaConnectionError):
            for piece in client.chat_stream("m", [{"role": "user", "content": "Hi"}]):
                received.append(piece)
        self.assertEqual(received, ["partial"])

    def test_mid_stream_error_object_raises_ollama_error(self) -> None:
        transport = StreamTransport(
            ndjson(
                chunk("Start"),
                {"error": "an error was encountered while running the model"},
            )
        )
        client = self.make_client(transport)
        received: list[str] = []
        with self.assertRaises(OllamaError) as ctx:
            for piece in client.chat_stream("m", [{"role": "user", "content": "Hi"}]):
                received.append(piece)
        self.assertNotIsInstance(ctx.exception, OllamaConnectionError)
        self.assertIn("an error was encountered", str(ctx.exception))
        self.assertEqual(received, ["Start"])

    def test_invalid_json_line_raises_ollama_error(self) -> None:
        transport = StreamTransport(ndjson(chunk("Start")) + "{not json\n")
        client = self.make_client(transport)
        with self.assertRaises(OllamaError) as ctx:
            list(client.chat_stream("m", [{"role": "user", "content": "Hi"}]))
        self.assertNotIsInstance(ctx.exception, OllamaConnectionError)

    def test_existing_chat_still_non_streaming(self) -> None:
        transport = StreamTransport(
            json.dumps({"message": {"role": "assistant", "content": "Full"}})
        )
        client = self.make_client(transport)
        self.assertEqual(
            client.chat("m", [{"role": "user", "content": "Hi"}]), "Full"
        )
        self.assertIs(transport.body_json(transport.last)["stream"], False)


# ---------------------------------------------------------------------------
# Streaming route: validation
# ---------------------------------------------------------------------------


class StreamValidationTests(StreamingRouteTestCase):
    def test_missing_story_returns_404_json(self) -> None:
        response = self.stream(9999, "Hello")
        self.assertEqual(response.status_code, 404, response.text)
        self.assertTrue(
            response.headers["content-type"].startswith("application/json"),
            response.headers["content-type"],
        )
        self.assertNotEqual(response.json().get("detail"), "Not Found")
        self.assertEqual(self.fake.stream_calls, [])

    def test_blank_content_returns_400_json(self) -> None:
        story = self.create_story()
        for content in ("", "   ", "\n\t"):
            with self.subTest(content=content):
                response = self.stream(story["id"], content)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertTrue(
                    response.headers["content-type"].startswith("application/json")
                )
                self.assertIn("detail", response.json())
        self.assertEqual(self.fake.stream_calls, [])
        self.assertEqual(self.messages_in_db(story["id"]), [])

    def test_missing_model_returns_400_json(self) -> None:
        self.default_model = ""
        self.rebuild()
        story = self.create_story()
        response = self.stream(story["id"], "Hello")
        self.assertEqual(response.status_code, 400, response.text)
        self.assertTrue(
            response.headers["content-type"].startswith("application/json")
        )
        self.assertIn("No model specified", response.json()["detail"])
        self.assertEqual(self.fake.stream_calls, [])

    def test_missing_story_checked_before_blank_content(self) -> None:
        response = self.stream(9999, "   ")
        self.assertEqual(response.status_code, 404, response.text)
        self.assertNotEqual(response.json().get("detail"), "Not Found")


# ---------------------------------------------------------------------------
# Streaming route: success
# ---------------------------------------------------------------------------


class StreamSuccessTests(StreamingRouteTestCase):
    def test_returns_event_stream_with_headers(self) -> None:
        story = self.create_story()
        response = self.stream(story["id"])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(
            response.headers["content-type"].startswith("text/event-stream"),
            response.headers["content-type"],
        )
        self.assertEqual(response.headers.get("cache-control"), "no-cache")
        self.assertEqual(response.headers.get("x-accel-buffering"), "no")

    def test_emits_deltas_in_order_then_done(self) -> None:
        story = self.create_story("Tavern")
        self.rebuild(FakeStreamingOllamaClient(["Well", " met", ", traveler."]))
        response = self.stream(story["id"], "Hello, keeper")
        self.assertEqual(response.status_code, 200, response.text)
        events = parse_sse(response.text)
        self.assertEqual(
            [name for name, _ in events], ["delta", "delta", "delta", "done"]
        )
        self.assertEqual(
            [data for _, data in events[:3]],
            [{"content": "Well"}, {"content": " met"}, {"content": ", traveler."}],
        )
        done = events[-1][1]
        self.assertEqual(
            set(done), {"story", "model", "user_message", "assistant_message"}
        )
        self.assertEqual(done["story"]["id"], story["id"])
        self.assertEqual(done["model"], DEFAULT_MODEL)
        self.assertEqual(done["user_message"]["role"], "user")
        self.assertEqual(done["user_message"]["content"], "Hello, keeper")
        self.assertEqual(done["assistant_message"]["role"], "assistant")
        self.assertEqual(
            done["assistant_message"]["content"], "Well met, traveler."
        )
        self.assertLess(
            done["user_message"]["id"], done["assistant_message"]["id"]
        )

    def test_event_format_is_event_and_data_lines(self) -> None:
        story = self.create_story()
        self.rebuild(FakeStreamingOllamaClient(["Hi"]))
        text = self.stream(story["id"]).text.replace("\r\n", "\n")
        self.assertTrue(text.startswith("event: delta\ndata: "), text)
        self.assertIn("\n\nevent: done\ndata: ", text)

    def test_persists_both_messages(self) -> None:
        story = self.create_story("Tavern")
        self.rebuild(FakeStreamingOllamaClient(["Well ", "met."]))
        self.assertEqual(self.stream(story["id"], "Hello").status_code, 200)
        self.assertEqual(
            self.messages_in_db(story["id"]),
            [("user", "Hello"), ("assistant", "Well met.")],
        )
        data = self.client.get(f"/api/stories/{story['id']}").json()
        self.assertEqual(len(data["messages"]), 2)

    def test_done_story_has_bumped_updated_at(self) -> None:
        story = self.create_story("Tavern")
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute(
                    "UPDATE stories SET updated_at = ? WHERE id = ?",
                    ("2000-01-01T00:00:00.000000+00:00", story["id"]),
                )
        events = parse_sse(self.stream(story["id"]).text)
        done = events[-1][1]
        self.assertGreater(done["story"]["updated_at"], "2000-01-02")

    def test_chunks_with_newlines_and_unicode_survive(self) -> None:
        story = self.create_story()
        self.rebuild(
            FakeStreamingOllamaClient(["Line one\n", "Line two \u2014 caf\u00e9"])
        )
        events = parse_sse(self.stream(story["id"]).text)
        self.assertEqual(events[0], ("delta", {"content": "Line one\n"}))
        self.assertEqual(
            events[-1][1]["assistant_message"]["content"],
            "Line one\nLine two \u2014 caf\u00e9",
        )

    def test_empty_delta_chunks_are_not_emitted(self) -> None:
        story = self.create_story()
        self.rebuild(FakeStreamingOllamaClient(["A", "", "B"]))
        events = parse_sse(self.stream(story["id"]).text)
        self.assertEqual(
            events[:2], [("delta", {"content": "A"}), ("delta", {"content": "B"})]
        )
        self.assertEqual(len(events), 3)
        self.assertEqual(events[-1][0], "done")

    def test_non_streaming_route_still_works(self) -> None:
        story = self.create_story()
        response = self.client.post(
            f"/api/stories/{story['id']}/messages", json={"content": "Hi"}
        )
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(len(self.fake.chat_calls), 1)


# ---------------------------------------------------------------------------
# Streaming route: prompt and model selection
# ---------------------------------------------------------------------------


class StreamPromptTests(StreamingRouteTestCase):
    def test_first_turn_without_context_sends_only_user_message(self) -> None:
        story = self.store.create_story("Plain", style="")
        self.assertEqual(self.stream(story.id, "Hi").status_code, 200)
        self.assertEqual(len(self.fake.stream_calls), 1)
        self.assertEqual(
            self.fake.stream_calls[0]["messages"],
            [
                {
                    "role": "system",
                    "content": "There is a player insert character in this story who represents the user. "
                    "Never think, speak, feel, decide, or act on behalf of the user's character. "
                    "Only narrate the world, the environment, and the other characters (NPCs), "
                    "then stop to let the user decide their own character's thoughts, words, and actions.",
                },
                {"role": "user", "content": "Hi"},
            ],
        )

    def test_system_message_combines_setup_memory_characters_and_style(self) -> None:
        story = self.create_story(
            "Hollow",
            setup_prompt="  You are Eldric, a tavern keeper.  ",
            story_memory=" It is raining. ",
            visual_style="oil-painting",
        )
        self.store.add_character(
            story["id"],
            "Eldric",
            appearance="Grizzled innkeeper",
            notes="Knows every rumor",
        )
        self.store.add_character(story["id"], "Mara", appearance="Red-haired scout")
        self.store.add_character(story["id"], "Ghost")
        self.stream(story["id"], "Who are you?")
        messages = self.fake.stream_calls[0]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(
            messages[0]["content"],
            "You are Eldric, a tavern keeper.\n\n"
            "Story memory:\nIt is raining.\n\n"
            "Characters:\n"
            "- Eldric: Grizzled innkeeper (Knows every rumor)\n"
            "- Mara: Red-haired scout\n"
            "- Ghost\n\n"
            "Visual style: oil-painting\n\n"
            "There is a player insert character in this story who represents the user. "
            "Never think, speak, feel, decide, or act on behalf of the user's character. "
            "Only narrate the world, the environment, and the other characters (NPCs), "
            "then stop to let the user decide their own character's thoughts, words, and actions.",
        )
        self.assertEqual(messages[-1], {"role": "user", "content": "Who are you?"})

    def test_history_includes_prior_messages_in_order(self) -> None:
        story_obj = self.store.create_story("History", style="")
        story = {"id": story_obj.id}
        self.store.append_message(story["id"], "user", "First")
        self.store.append_message(story["id"], "assistant", "Second")
        self.stream(story["id"], "Third")
        self.assertEqual(
            self.fake.stream_calls[0]["messages"],
            [
                {
                    "role": "system",
                    "content": "There is a player insert character in this story who represents the user. "
                    "Never think, speak, feel, decide, or act on behalf of the user's character. "
                    "Only narrate the world, the environment, and the other characters (NPCs), "
                    "then stop to let the user decide their own character's thoughts, words, and actions.",
                },
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Second"},
                {"role": "user", "content": "Third"},
            ],
        )

    def test_streaming_and_non_streaming_send_same_messages(self) -> None:
        story = self.create_story(
            "Same", setup_prompt="Setup", story_memory="Memory"
        )
        self.store.append_message(story["id"], "user", "Earlier")
        self.store.append_message(story["id"], "assistant", "Reply")
        self.client.post(
            f"/api/stories/{story['id']}/messages", json={"content": "Next"}
        )
        messages = self.store.list_messages(story["id"])
        self.store.rollback_to_message(story["id"], messages[1].id)
        self.stream(story["id"], "Next")
        self.assertEqual(
            self.fake.chat_calls[0]["messages"],
            self.fake.stream_calls[0]["messages"],
        )

    def test_forwards_options(self) -> None:
        story = self.create_story()
        self.stream(story["id"], "Hi", options={"temperature": 0.2})
        self.assertEqual(
            self.fake.stream_calls[0]["options"], {"temperature": 0.2}
        )

    def test_request_model_wins(self) -> None:
        story = self.create_story(model=STORY_MODEL)
        events = parse_sse(
            self.stream(story["id"], "Hi", model=REQUEST_MODEL).text
        )
        self.assertEqual(self.fake.stream_calls[0]["model"], REQUEST_MODEL)
        self.assertEqual(events[-1][1]["model"], REQUEST_MODEL)

    def test_story_model_used_when_request_has_none(self) -> None:
        story = self.create_story(model=STORY_MODEL)
        self.stream(story["id"], "Hi")
        self.assertEqual(self.fake.stream_calls[0]["model"], STORY_MODEL)

    def test_settings_model_used_when_story_has_none(self) -> None:
        story = self.create_story()
        self.stream(story["id"], "Hi", model="   ")
        self.assertEqual(self.fake.stream_calls[0]["model"], DEFAULT_MODEL)


# ---------------------------------------------------------------------------
# Streaming route: errors
# ---------------------------------------------------------------------------


class StreamErrorTests(StreamingRouteTestCase):
    def assert_error_event(self, response, detail_contains: str) -> dict:
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(
            response.headers["content-type"].startswith("text/event-stream")
        )
        events = parse_sse(response.text)
        self.assertTrue(events, response.text)
        name, data = events[-1]
        self.assertEqual(name, "error", events)
        self.assertIn(detail_contains, data["detail"])
        self.assertNotIn("done", [n for n, _ in events])
        return data

    def test_connection_error_before_chunks_emits_error_and_saves_nothing(self) -> None:
        story = self.create_story()
        self.rebuild(
            FakeStreamingOllamaClient(
                error=OllamaConnectionError("Could not connect to Ollama")
            )
        )
        response = self.stream(story["id"], "Hello")
        self.assert_error_event(response, "Could not connect to Ollama")
        self.assertEqual(self.messages_in_db(story["id"]), [])

    def test_ollama_error_mid_stream_emits_deltas_then_error(self) -> None:
        story = self.create_story()
        self.rebuild(
            FakeStreamingOllamaClient(
                ["Once ", "upon "],
                error=OllamaError("an error was encountered while running the model"),
                error_after=2,
            )
        )
        response = self.stream(story["id"], "Hello")
        events = parse_sse(response.text)
        self.assertEqual(
            [name for name, _ in events], ["delta", "delta", "error"]
        )
        self.assert_error_event(response, "an error was encountered")
        self.assertEqual(self.messages_in_db(story["id"]), [])

    def test_connection_error_mid_stream_keeps_prior_messages(self) -> None:
        story = self.create_story()
        self.store.append_message(story["id"], "user", "Earlier")
        self.store.append_message(story["id"], "assistant", "Reply")
        self.rebuild(
            FakeStreamingOllamaClient(
                ["Partial"],
                error=OllamaConnectionError("connection dropped"),
                error_after=1,
            )
        )
        response = self.stream(story["id"], "Hello")
        self.assert_error_event(response, "connection dropped")
        self.assertEqual(
            self.messages_in_db(story["id"]),
            [("user", "Earlier"), ("assistant", "Reply")],
        )

    def test_empty_streamed_reply_emits_error_and_saves_nothing(self) -> None:
        story = self.create_story()
        self.rebuild(FakeStreamingOllamaClient([]))
        response = self.stream(story["id"], "Hello")
        self.assert_error_event(response, "Ollama returned an empty reply.")
        self.assertEqual(self.messages_in_db(story["id"]), [])

    def test_whitespace_only_streamed_reply_emits_error(self) -> None:
        story = self.create_story()
        self.rebuild(FakeStreamingOllamaClient(["  ", "\n"]))
        response = self.stream(story["id"], "Hello")
        self.assert_error_event(response, "Ollama returned an empty reply.")
        self.assertEqual(self.messages_in_db(story["id"]), [])

    def test_story_can_continue_after_stream_failure(self) -> None:
        story = self.create_story()
        self.rebuild(FakeStreamingOllamaClient(error=OllamaError("boom")))
        self.stream(story["id"], "Hello")
        self.rebuild(FakeStreamingOllamaClient(["Recovered."]))
        events = parse_sse(self.stream(story["id"], "Again").text)
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(
            self.messages_in_db(story["id"]),
            [("user", "Again"), ("assistant", "Recovered.")],
        )

    def test_real_client_end_to_end_through_mock_transport(self) -> None:
        story = self.create_story()
        transport = StreamTransport(
            ndjson(chunk("Real "), chunk("stream."), chunk("", done=True))
        )
        settings = Settings(ollama_model=DEFAULT_MODEL, db_path=str(self.db_path))
        app = create_app(
            settings=settings,
            ollama_client=OllamaClient(BASE_URL, transport=transport.transport),
            story_store=self.store,
        )
        response = TestClient(app).post(
            f"/api/stories/{story['id']}/messages/stream", json={"content": "Hi"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        events = parse_sse(response.text)
        self.assertEqual(
            [name for name, _ in events], ["delta", "delta", "done"]
        )
        self.assertEqual(
            self.messages_in_db(story["id"]),
            [("user", "Hi"), ("assistant", "Real stream.")],
        )


# ---------------------------------------------------------------------------
# Mobile UI
# ---------------------------------------------------------------------------


class StreamingUiTests(unittest.TestCase):
    def js(self) -> str:
        return (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    def test_js_calls_streaming_endpoint(self) -> None:
        self.assertIn("/messages/stream", self.js())

    def test_js_reads_stream_incrementally(self) -> None:
        js = self.js()
        self.assertIn("getReader", js)
        self.assertIn("TextDecoder", js)

    def test_js_handles_delta_done_and_error_events(self) -> None:
        js = self.js()
        for name in ("delta", "done", "error"):
            with self.subTest(event=name):
                self.assertRegex(js, r"""["']""" + name + r"""["']""")
        self.assertIn("event:", js)

    def test_js_restores_draft_on_failure(self) -> None:
        js = self.js()
        self.assertRegex(
            js, r"elements\.messageInput\.value\s*=\s*(draft|content)\b"
        )

    def test_js_still_uses_text_content(self) -> None:
        self.assertIn("textContent", self.js())
        self.assertNotIn("innerHTML", self.js())


if __name__ == "__main__":
    unittest.main()
