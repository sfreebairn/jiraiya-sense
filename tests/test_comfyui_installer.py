"""Tests for the ComfyUI / checkpoint steps of the Windows installer.

Stdlib unittest only. These inspect the PowerShell scripts as text so they
run offline on any operating system.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SETUP_PS1 = REPO_ROOT / "scripts" / "setup.ps1"
START_PS1 = REPO_ROOT / "scripts" / "start.ps1"
START_BAT = REPO_ROOT / "start.bat"

COMFY_URL = (
    "https://github.com/Comfy-Org/ComfyUI/releases/download/v0.49.0/"
    "ComfyUI_windows_portable_nvidia_cu126.7z"
)
CHECKPOINT_URL = (
    "https://huggingface.co/shootstuff/LUSTIFY-v2.0/resolve/main/"
    "lustifySDXLNSFWSFW_v20.safetensors"
)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def code_only(text: str) -> str:
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )


def function_body(text: str, name: str) -> str:
    match = re.search(
        r"^function\s+" + re.escape(name) + r"\b.*?^\}",
        text,
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    if match is None:
        raise AssertionError(f"function {name} not found")
    return match.group(0)


class SetupComfyUIParameterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = read(SETUP_PS1)

    def test_optional_parameters_exist(self) -> None:
        for expected in (
            "[switch]$SkipComfyUI",
            "[string]$ComfyUIPath",
            "[string]$CheckpointUrl",
            "[string]$CheckpointFile",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, self.text)

    def test_existing_parameters_are_kept(self) -> None:
        self.assertIn("[string]$DefaultModel", self.text)
        self.assertIn("[switch]$SkipModelPull", self.text)

    def test_default_comfyui_path_is_under_user_profile(self) -> None:
        self.assertIn(
            'Join-Path $env:USERPROFILE "ComfyUI_windows_portable"', self.text
        )

    def test_default_checkpoint_url_and_file(self) -> None:
        self.assertRegex(
            self.text,
            r'\[string\]\$CheckpointUrl\s*=\s*"' + re.escape(CHECKPOINT_URL) + '"',
        )
        self.assertRegex(
            self.text,
            r'\[string\]\$CheckpointFile\s*=\s*"lustifySDXLNSFWSFW_v20\.safetensors"',
        )


class SetupComfyUIInstallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = read(SETUP_PS1)
        self.code = code_only(self.text)

    def test_uses_cu126_portable_build_for_pascal(self) -> None:
        self.assertIn(COMFY_URL, self.text)
        self.assertNotIn("portable_nvidia.7z", self.text)

    def test_skips_comfyui_when_main_py_exists(self) -> None:
        self.assertIn('Join-Path $ComfyUIPath "ComfyUI\\main.py"', self.code)
        self.assertRegex(
            self.code,
            r"if \(Test-Path -LiteralPath \$ComfyUIMain\) \{\s*"
            r'Write-Ok "ComfyUI already installed',
        )

    def test_skip_switch_skips_comfyui_and_checkpoint(self) -> None:
        self.assertRegex(self.code, r"if \(\$SkipComfyUI\) \{")
        self.assertIn("-SkipComfyUI", self.text)

    def test_downloads_use_curl_with_resume_and_retries(self) -> None:
        body = function_body(self.code, "Save-RemoteFile")
        self.assertIn("curl.exe", body)
        self.assertRegex(body, r"-L --fail --retry 3 -C - -o \$part \$Url")
        self.assertNotIn("Invoke-WebRequest", self.code)

    def test_downloads_go_to_part_file_and_rename_only_after_success(self) -> None:
        body = function_body(self.code, "Save-RemoteFile")
        self.assertIn('$part = "$Destination.part"', body)
        move = body.index("Move-Item -LiteralPath $part -Destination $Destination")
        failure = body.index("if ($code -ne 0)")
        self.assertLess(failure, move, "rename must happen after the failure check")
        self.assertRegex(body[failure:move], r"return \$false")

    def test_download_skips_when_destination_exists(self) -> None:
        body = function_body(self.code, "Save-RemoteFile")
        self.assertRegex(
            body,
            r"if \(Test-Path -LiteralPath \$Destination\) \{[\s\S]*?return \$true",
        )

    def test_curl_is_not_piped_so_progress_renders(self) -> None:
        for line in self.code.splitlines():
            if "curl" in line.lower():
                self.assertNotIn("Out-Host", line)
                self.assertNotIn("|", line.replace("||", ""))

    def test_extracts_with_7zip_or_installs_it_without_tar_fallback(self) -> None:
        body = function_body(self.code, "Expand-ComfyArchive")
        self.assertIn("7z.exe", self.text)
        self.assertIn("7-Zip\\7z.exe", self.text)
        self.assertIn('"7zip.7zip"', body)
        # Windows tar.exe cannot extract LZMA2 .7z archives.
        self.assertNotIn("tar.exe", body)
        self.assertRegex(body, r'"-o\$(parent|outDir)"')

    def test_extraction_avoids_double_nesting(self) -> None:
        body = function_body(self.code, "Expand-ComfyArchive")
        self.assertIn("Split-Path -Parent $Destination", body)
        self.assertIn(
            'Join-Path $parent "ComfyUI_windows_portable"', body
        )
        self.assertIn("Move-Item -LiteralPath $extracted -Destination $Destination", body)

    def test_archive_removed_after_extraction(self) -> None:
        self.assertIn(
            "Remove-Item -LiteralPath $archivePath -Force -ErrorAction SilentlyContinue",
            self.code,
        )

    def test_checkpoint_goes_into_comfyui_checkpoints_folder(self) -> None:
        self.assertIn(
            'Join-Path $ComfyUIPath "ComfyUI\\models\\checkpoints"', self.code
        )
        self.assertIn("Join-Path $checkpointDir $CheckpointFile", self.code)
        self.assertIn("-Url $CheckpointUrl -Destination $checkpointPath", self.code)

    def test_checkpoint_skipped_when_already_installed(self) -> None:
        self.assertRegex(
            self.code,
            r"if \(Test-Path -LiteralPath \$checkpointPath\) \{\s*"
            r'Write-Ok "Checkpoint already installed',
        )

    def test_existing_steps_are_kept(self) -> None:
        for expected in (
            "Git.Git",
            "Python.Python.3.12",
            "Ollama.Ollama",
            "requirements.txt",
            "nvidia-smi",
            "ollama pull",
            "GGML_CUDA_DISABLE_FUSION",
            "app.setup_check",
            "unittest discover -s tests",
            "Get-NetIPAddress",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, self.text)

    def test_comfyui_step_runs_before_verification(self) -> None:
        comfy = self.text.index("Step 6/8: ComfyUI")
        verify = self.text.index("Environment verification and tests")
        self.assertLess(comfy, verify)
        self.assertLess(self.text.index("Step 5/8: Ollama"), comfy)

    def test_warns_against_updating_dependencies_on_pascal(self) -> None:
        self.assertIn("update_comfyui_and_python_dependencies.bat", self.text)
        self.assertRegex(self.text, r"do not run update_comfyui_and_python_dependencies\.bat")

    def test_prints_start_bat_in_next_steps(self) -> None:
        self.assertIn(".\\start.bat", self.text)


class PowerShell51SafetyTests(unittest.TestCase):
    def test_scripts_avoid_powershell_7_only_syntax(self) -> None:
        for path in (SETUP_PS1, START_PS1):
            code = code_only(read(path))
            with self.subTest(path=path.name):
                for token in ("&&", "||", "??"):
                    self.assertNotIn(token, code, f"PS7-only {token!r} in {path.name}")
                self.assertIsNone(re.search(r"\?\.", code), "PS7-only '?.'")
                self.assertIsNone(
                    re.search(r"\?\s*[^:\n]+\s*:\s", code.replace("http:", "").replace("https:", "")),
                    "possible PS7 ternary",
                )
                for param in ("-SkipHttpErrorCheck", "-Parallel", "-AsByteStream"):
                    self.assertNotIn(param, code)


class StartScriptTests(unittest.TestCase):
    def test_start_bat_calls_start_ps1(self) -> None:
        self.assertTrue(START_BAT.is_file(), "start.bat is missing")
        text = START_BAT.read_text(encoding="utf-8", errors="replace").lower()
        self.assertIn("powershell", text)
        self.assertIn("-executionpolicy bypass", text)
        self.assertIn("scripts\\start.ps1", text.replace("/", "\\"))
        self.assertIn("%*", text)

    def test_start_ps1_launches_comfyui_and_server(self) -> None:
        self.assertTrue(START_PS1.is_file(), "scripts/start.ps1 is missing")
        text = read(START_PS1)
        for expected in (
            "[string]$ComfyUIPath",
            "[switch]$SkipComfyUI",
            'Join-Path $env:USERPROFILE "ComfyUI_windows_portable"',
            "run_nvidia_gpu.bat",
            "/system_stats",
            "-m uvicorn app.main:app --host 0.0.0.0",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, text)


if __name__ == "__main__":
    unittest.main()
