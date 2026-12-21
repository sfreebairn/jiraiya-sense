"""Minimal standard-library WebSocket client for ComfyUI progress events."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import secrets
import socket
import ssl
import struct
import threading
from urllib.parse import quote, urlsplit

logger = logging.getLogger(__name__)
_WEBSOCKET_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def parse_progress_message(message: str | bytes | dict) -> tuple[int, int, str | None] | None:
    if isinstance(message, bytes):
        try:
            message = message.decode("utf-8")
        except UnicodeDecodeError:
            return None
    if isinstance(message, str):
        try:
            message = json.loads(message)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
    if not isinstance(message, dict) or message.get("type") != "progress":
        return None
    data = message.get("data")
    if not isinstance(data, dict):
        return None
    step = data.get("value")
    total = data.get("max")
    if (
        isinstance(step, bool)
        or isinstance(total, bool)
        or not isinstance(step, (int, float))
        or not isinstance(total, (int, float))
        or total <= 0
    ):
        return None
    try:
        if not float(step).is_integer() or not float(total).is_integer():
            return None
        step = int(step)
        total = int(total)
    except (OverflowError, ValueError):
        return None
    prompt_id = data.get("prompt_id")
    if prompt_id is not None and not isinstance(prompt_id, str):
        return None
    return step, total, prompt_id


class ComfyProgressListener:
    """Receive progress messages on a daemon thread without external packages."""

    def __init__(self, base_url: str, client_id: str, on_progress) -> None:
        self.base_url = base_url.rstrip("/")
        self.client_id = client_id
        self.on_progress = on_progress
        self._stop_event = threading.Event()
        self._socket_lock = threading.Lock()
        self._socket: socket.socket | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        try:
            self._thread.start()
        except (OSError, RuntimeError) as exc:
            logger.info("ComfyUI progress listener could not start: %s", exc)

    def stop(self) -> None:
        self._stop_event.set()
        with self._socket_lock:
            connection = self._socket
            self._socket = None
        if connection is not None:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                connection.close()
            except OSError:
                pass
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            try:
                thread.join(timeout=1)
            except RuntimeError as exc:
                logger.info("ComfyUI progress listener could not stop cleanly: %s", exc)

    def _run(self) -> None:
        connection: socket.socket | None = None
        try:
            parsed = urlsplit(self.base_url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError(f"Unsupported ComfyUI URL: {self.base_url}")
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            connection = socket.create_connection((parsed.hostname, port), timeout=2)
            connection.settimeout(0.5)
            if parsed.scheme == "https":
                connection = ssl.create_default_context().wrap_socket(
                    connection, server_hostname=parsed.hostname
                )
                connection.settimeout(0.5)
            with self._socket_lock:
                if self._stop_event.is_set():
                    connection.close()
                    return
                self._socket = connection

            key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
            host = parsed.hostname if port in (80, 443) else f"{parsed.hostname}:{port}"
            path = f"/ws?clientId={quote(self.client_id, safe='')}"
            request = (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: {host}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
            connection.sendall(request)
            response = self._read_handshake(connection)
            self._validate_handshake(response, key)
            self._read_frames(connection)
        except (OSError, ValueError, ssl.SSLError) as exc:
            if not self._stop_event.is_set():
                logger.info("ComfyUI progress listener stopped: %s", exc)
        finally:
            if connection is not None:
                with self._socket_lock:
                    if self._socket is connection:
                        self._socket = None
                try:
                    connection.close()
                except OSError:
                    pass

    @staticmethod
    def _read_handshake(connection: socket.socket) -> bytes:
        response = bytearray()
        while not response.endswith(b"\r\n\r\n"):
            try:
                chunk = connection.recv(1)
            except socket.timeout:
                continue
            if not chunk:
                raise OSError("ComfyUI closed the WebSocket handshake")
            response.extend(chunk)
            if len(response) > 16384:
                raise ValueError("ComfyUI WebSocket handshake is too large")
        return bytes(response)

    @staticmethod
    def _validate_handshake(response: bytes, key: str) -> None:
        lines = response.decode("latin-1").split("\r\n")
        if not lines or " 101 " not in f" {lines[0]} ":
            raise ValueError("ComfyUI rejected the WebSocket upgrade")
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                headers[name.strip().lower()] = value.strip()
        expected = base64.b64encode(
            hashlib.sha1((key + _WEBSOCKET_GUID).encode("ascii")).digest()
        ).decode("ascii")
        connection_header = {
            value.strip().lower()
            for value in headers.get("connection", "").split(",")
        }
        if (
            headers.get("sec-websocket-accept") != expected
            or headers.get("upgrade", "").lower() != "websocket"
            or "upgrade" not in connection_header
        ):
            raise ValueError("ComfyUI returned an invalid WebSocket handshake")

    def _recv_exact(self, connection: socket.socket, length: int) -> bytes | None:
        result = bytearray()
        while len(result) < length and not self._stop_event.is_set():
            try:
                chunk = connection.recv(length - len(result))
            except socket.timeout:
                continue
            if not chunk:
                return None
            result.extend(chunk)
        return bytes(result) if len(result) == length else None

    @staticmethod
    def _client_frame(opcode: int, payload: bytes) -> bytes:
        mask = secrets.token_bytes(4)
        masked = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
        length = len(payload)
        if length < 126:
            header = bytes((0x80 | opcode, 0x80 | length))
        elif length < 65536:
            header = bytes((0x80 | opcode, 0x80 | 126)) + struct.pack("!H", length)
        else:
            header = bytes((0x80 | opcode, 0x80 | 127)) + struct.pack("!Q", length)
        return header + mask + masked

    def _read_frames(self, connection: socket.socket) -> None:
        fragmented_opcode: int | None = None
        fragments = bytearray()

        def read_part(length: int) -> bytes | None:
            payload = self._recv_exact(connection, length)
            if payload is None and not self._stop_event.is_set():
                logger.info("ComfyUI progress WebSocket closed unexpectedly")
            return payload

        while not self._stop_event.is_set():
            header = read_part(2)
            if header is None:
                return
            first, second = header
            final = bool(first & 0x80)
            opcode = first & 0x0F
            masked = bool(second & 0x80)
            length = second & 0x7F
            if length == 126:
                extension = read_part(2)
                if extension is None:
                    return
                length = struct.unpack("!H", extension)[0]
            elif length == 127:
                extension = read_part(8)
                if extension is None:
                    return
                length = struct.unpack("!Q", extension)[0]
            mask = read_part(4) if masked else None
            if masked and mask is None:
                return
            payload = read_part(length)
            if payload is None:
                return
            if mask is not None:
                payload = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))

            if opcode == 0x8:
                try:
                    connection.sendall(self._client_frame(0x8, payload))
                except OSError:
                    pass
                return
            if opcode == 0x9:
                connection.sendall(self._client_frame(0xA, payload))
                continue
            if opcode in (0x1, 0x2):
                fragmented_opcode = opcode
                fragments = bytearray(payload)
            elif opcode == 0x0 and fragmented_opcode is not None:
                fragments.extend(payload)
            else:
                continue
            if final and fragmented_opcode is not None:
                if fragmented_opcode == 0x1:
                    try:
                        event = parse_progress_message(bytes(fragments))
                    except (UnicodeDecodeError, ValueError):
                        event = None
                    if event is not None:
                        try:
                            self.on_progress(*event)
                        except Exception as exc:
                            logger.info("ComfyUI progress callback failed: %s", exc)
                fragmented_opcode = None
                fragments.clear()
