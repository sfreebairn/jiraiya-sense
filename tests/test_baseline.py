"""Baseline regression tests for Jiraiya Sense (stdlib unittest only)."""

from __future__ import annotations

import os
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from app.config import Settings, load_settings
from app.main import app, create_app

SETTING_ENV_VARS = (
    "JIRAIYA_HOST",
    "JIRAIYA_PORT",
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "IMAGE_BACKEND_URL",
    "DATA_DIR",
)


def _env_without_settings(**overrides: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in SETTING_ENV_VARS}
    env.update(overrides)
    return env


class LoadSettingsTests(unittest.TestCase):
    def test_defaults(self) -> None:
        with mock.patch.dict(os.environ, _env_without_settings(), clear=True):
            settings = load_settings()
        self.assertEqual(
            settings,
            Settings(
                host="0.0.0.0",
                port=8000,
                ollama_base_url="http://127.0.0.1:11434",
                ollama_model="",
                image_backend_url="http://127.0.0.1:8188",
                data_dir="data",
            ),
        )

    def test_env_overrides(self) -> None:
        overrides = {
            "JIRAIYA_HOST": "127.0.0.1",
            "JIRAIYA_PORT": "9001",
            "OLLAMA_BASE_URL": "http://localhost:11435",
            "OLLAMA_MODEL": "my-roleplay-model",
            "IMAGE_BACKEND_URL": "http://localhost:7860",
            "DATA_DIR": "my-data",
        }
        with mock.patch.dict(os.environ, _env_without_settings(**overrides), clear=True):
            settings = load_settings()
        self.assertEqual(settings.host, "127.0.0.1")
        self.assertEqual(settings.port, 9001)
        self.assertEqual(settings.ollama_base_url, "http://localhost:11435")
        self.assertEqual(settings.ollama_model, "my-roleplay-model")
        self.assertEqual(settings.image_backend_url, "http://localhost:7860")
        self.assertEqual(settings.data_dir, "my-data")

    def test_blank_env_values_fall_back_to_defaults(self) -> None:
        with mock.patch.dict(
            os.environ, _env_without_settings(JIRAIYA_HOST="  ", OLLAMA_MODEL=""), clear=True
        ):
            settings = load_settings()
        self.assertEqual(settings.host, "0.0.0.0")
        self.assertEqual(settings.ollama_model, "")

    def test_invalid_port_raises_value_error(self) -> None:
        with mock.patch.dict(
            os.environ, _env_without_settings(JIRAIYA_PORT="not-a-port"), clear=True
        ):
            with self.assertRaises(ValueError):
                load_settings()


class HealthEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health_returns_ok(self) -> None:
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"status": "ok", "app": "Jiraiya Sense", "version": "0.1.0"},
        )

    def test_create_app_uses_given_settings(self) -> None:
        settings = Settings(port=8123)
        custom_app = create_app(settings)
        self.assertIs(custom_app.state.settings, settings)
        response = TestClient(custom_app).get("/api/health")
        self.assertEqual(response.status_code, 200)


class IndexPageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_index_returns_html(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/html"))
        self.assertIn("Jiraiya Sense", response.text)

    def test_index_is_mobile_responsive_dark_shell(self) -> None:
        html = self.client.get("/").text
        self.assertIn('name="viewport"', html)
        self.assertIn("width=device-width", html)
        self.assertIn("color-scheme: dark", html)
        self.assertIn("/api/health", html)


if __name__ == "__main__":
    unittest.main()
