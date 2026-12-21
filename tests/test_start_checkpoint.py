"""Tests that scripts/start.ps1 pins the ComfyUI image checkpoint.

Stdlib unittest only. The script is inspected as text so the tests run
offline on any operating system.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
START_PS1 = REPO_ROOT / "scripts" / "start.ps1"

DEFAULT_CHECKPOINT = "lustifySDXLNSFWSFW_v20.safetensors"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def code_only(text: str) -> str:
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )


class StartScriptCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = read(START_PS1)
        self.code = code_only(self.text)

    def test_checkpoint_file_parameter_defaults_to_lustify(self) -> None:
        self.assertRegex(
            self.code,
            r'\[string\]\$CheckpointFile\s*=\s*"' + re.escape(DEFAULT_CHECKPOINT) + r'"',
        )

    def test_pins_checkpoint_when_env_unset_or_blank(self) -> None:
        self.assertRegex(
            self.code,
            r"\[string\]::IsNullOrWhiteSpace\(\$env:COMFYUI_CHECKPOINT\)",
            "start.ps1 should check whether COMFYUI_CHECKPOINT is unset or blank",
        )
        self.assertIn("$env:COMFYUI_CHECKPOINT = $CheckpointFile", self.code)

    def test_explicit_checkpoint_file_overrides_env(self) -> None:
        self.assertRegex(
            self.code,
            r'\$PSBoundParameters\.ContainsKey\("CheckpointFile"\)',
        )

    def test_existing_env_override_is_respected(self) -> None:
        # Every assignment to the env var must be guarded, so an existing
        # non-blank COMFYUI_CHECKPOINT survives unless -CheckpointFile is passed.
        assignments = [
            m.start()
            for m in re.finditer(r"\$env:COMFYUI_CHECKPOINT\s*=", self.code)
        ]
        self.assertTrue(assignments, "start.ps1 never sets COMFYUI_CHECKPOINT")
        guard = self.code.find("[string]::IsNullOrWhiteSpace($env:COMFYUI_CHECKPOINT)")
        bound = self.code.find('$PSBoundParameters.ContainsKey("CheckpointFile")')
        self.assertGreaterEqual(guard, 0)
        self.assertGreaterEqual(bound, 0)
        for pos in assignments:
            self.assertGreater(pos, min(guard, bound))
        self.assertIn("} else {\n    $env:COMFYUI_CHECKPOINT = $env:COMFYUI_CHECKPOINT.Trim()", self.code)

    def test_checkpoint_is_set_before_uvicorn_starts(self) -> None:
        pin = self.code.find("$env:COMFYUI_CHECKPOINT =")
        uvicorn = self.code.find("-m uvicorn app.main:app")
        self.assertGreaterEqual(pin, 0)
        self.assertGreaterEqual(uvicorn, 0)
        self.assertLess(pin, uvicorn)

    def test_start_ps1_stays_powershell_51_compatible(self) -> None:
        for token in ("&&", "||", "??"):
            self.assertNotIn(token, self.code, f"PS7-only {token!r}")
        self.assertIsNone(re.search(r"\?\.", self.code), "PS7-only '?.'")
        self.assertIsNone(
            re.search(r"\$\w+\s*\?\s*[^:\n]+\s*:\s", self.code),
            "possible PS7 ternary",
        )
        for param in ("-SkipHttpErrorCheck", "-Parallel", "-AsByteStream"):
            self.assertNotIn(param, self.code)


if __name__ == "__main__":
    unittest.main()
