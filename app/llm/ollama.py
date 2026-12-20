"""Synchronous HTTP client for the local Ollama API."""

from __future__ import annotations

import json
from collections.abc import Iterator

import httpx


class OllamaError(Exception):
    """Ollama answered, but with an error (bad status or bad body)."""


class OllamaConnectionError(OllamaError):
    """Ollama could not be reached (connection refused, timeout, DNS, ...)."""


def _status_error_message(response: httpx.Response) -> str:
    """Build the error message for a non-2xx Ollama response.

    Includes Ollama's JSON "error" text when present, e.g.
    "Ollama returned HTTP 500: CUDA error: ...".
    """
    message = f"Ollama returned HTTP {response.status_code}"
    try:
        data = response.json()
    except (ValueError, TypeError):
        return message
    if isinstance(data, dict):
        detail = data.get("error")
        if isinstance(detail, str) and detail.strip():
            return f"{message}: {detail.strip()}"
    return message


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.transport = transport

    def _client(self) -> httpx.Client:
        return httpx.Client(timeout=self.timeout, transport=self.transport)

    def list_models(self) -> list[str]:
        try:
            with self._client() as client:
                response = client.get(f"{self.base_url}/api/tags")
        except httpx.TransportError as exc:
            raise OllamaConnectionError(str(exc) or "Could not connect to Ollama") from exc

        if not 200 <= response.status_code < 300:
            raise OllamaError(_status_error_message(response))

        try:
            data = response.json()
        except (ValueError, TypeError) as exc:
            raise OllamaError("Ollama returned invalid JSON") from exc

        if not isinstance(data, dict):
            raise OllamaError("Ollama returned invalid JSON")

        models = data.get("models", [])
        if not isinstance(models, list):
            raise OllamaError("Ollama returned invalid JSON")

        names: list[str] = []
        for model in models:
            if not isinstance(model, dict) or not isinstance(model.get("name"), str):
                raise OllamaError("Ollama returned invalid JSON")
            names.append(model["name"])
        return names

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: dict | None = None,
        format: str | dict | None = None,
    ) -> str:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")

        body: dict = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if options is not None:
            body["options"] = options
        if format is not None:
            body["format"] = format

        try:
            with self._client() as client:
                response = client.post(f"{self.base_url}/api/chat", json=body)
        except httpx.TransportError as exc:
            raise OllamaConnectionError(str(exc) or "Could not connect to Ollama") from exc

        if not 200 <= response.status_code < 300:
            raise OllamaError(_status_error_message(response))

        try:
            data = response.json()
        except (ValueError, TypeError) as exc:
            raise OllamaError("Ollama returned invalid JSON") from exc

        if not isinstance(data, dict):
            raise OllamaError("Ollama returned invalid JSON")

        message = data.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise OllamaError("Ollama response is missing message content")
        content = message["content"]
        if not isinstance(content, str):
            raise OllamaError("Ollama response content is not a string")
        return content

    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: dict | None = None,
    ) -> Iterator[str]:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")

        body: dict = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        if options is not None:
            body["options"] = options

        try:
            with self._client() as client:
                with client.stream("POST", f"{self.base_url}/api/chat", json=body) as response:
                    if not 200 <= response.status_code < 300:
                        response.read()
                        raise OllamaError(_status_error_message(response))

                    for line in response.iter_lines():
                        if not line or not line.strip():
                            continue
                        try:
                            chunk = json.loads(line)
                        except (json.JSONDecodeError, TypeError, ValueError) as exc:
                            raise OllamaError("Ollama returned invalid JSON") from exc
                        if not isinstance(chunk, dict):
                            raise OllamaError("Ollama returned invalid JSON")

                        error = chunk.get("error")
                        if error:
                            raise OllamaError(str(error))

                        message = chunk.get("message")
                        if isinstance(message, dict):
                            content = message.get("content")
                            if isinstance(content, str) and content:
                                yield content

                        if chunk.get("done") is True:
                            break
        except httpx.RequestError as exc:
            raise OllamaConnectionError(
                str(exc) or "Could not connect to Ollama"
            ) from exc

    def unload_model(self, model: str) -> None:
        body = {"model": model, "keep_alive": 0}
        try:
            with self._client() as client:
                response = client.post(f"{self.base_url}/api/generate", json=body)
        except httpx.TransportError as exc:
            raise OllamaConnectionError(str(exc) or "Could not connect to Ollama") from exc

        if not 200 <= response.status_code < 300:
            raise OllamaError(_status_error_message(response))
        return None
