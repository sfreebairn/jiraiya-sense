"""Regression tests for 7-Zip lookup and .7z archive retention in setup.ps1.

Background: on Sean's PC, winget installed 7-Zip ("Successfully installed"),
but setup printed "7-Zip is not available; trying tar.exe instead.", tar.exe
failed with "LZMA codec is unsupported", and the downloaded ~2 GB archive was
deleted.

Stdlib unittest only. Text checks run everywhere; the behavioral checks run
the real PowerShell functions when pwsh is available (skipped otherwise).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SETUP_PS1 = REPO_ROOT / "scripts" / "setup.ps1"


def _find_pwsh() -> str | None:
    for candidate in ("/tmp/pwsh/pwsh", shutil.which("pwsh")):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


PWSH = _find_pwsh()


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


def comfy_install_block(code: str) -> str:
    start = code.index("$archivePath = Join-Path $comfyParent")
    end = code.index('$Problems += "ComfyUI download"', start)
    return code[start:end]


class SevenZipLookupTextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.code = code_only(read(SETUP_PS1))
        self.body = function_body(self.code, "Get-SevenZip")

    def test_lookup_refreshes_path_from_registry(self) -> None:
        self.assertIn("Update-SessionPath", self.body)
        update = function_body(self.code, "Update-SessionPath")
        self.assertIn('[Environment]::GetEnvironmentVariable("Path", "Machine")', update)
        self.assertIn('[Environment]::GetEnvironmentVariable("Path", "User")', update)

    def test_path_is_refreshed_after_winget_installs_7zip(self) -> None:
        expand = function_body(self.code, "Expand-ComfyArchive")
        winget = expand.index('"7zip.7zip"')
        after = expand[winget:]
        self.assertIn("Get-SevenZip", after)
        self.assertTrue(
            "Update-SessionPath" in after or "Update-SessionPath" in self.body,
            "PATH must be refreshed after winget installs 7-Zip",
        )
        winget_fn = function_body(self.code, "Install-WithWinget")
        self.assertIn("Update-SessionPath", winget_fn)

    def test_lookup_uses_get_command(self) -> None:
        self.assertIn("Get-Command $name", self.body)
        self.assertIn('"7z"', self.body)

    def test_lookup_checks_registry(self) -> None:
        for key in (r"HKLM:\SOFTWARE\7-Zip", r"HKCU:\SOFTWARE\7-Zip"):
            with self.subTest(key=key):
                self.assertIn(key, self.body)
        self.assertIn('"Path64"', self.body)
        self.assertIn('"Path"', self.body)

    def test_lookup_checks_standard_paths_and_winget_links(self) -> None:
        for expected in (
            "$env:ProgramFiles,",
            "${env:ProgramFiles(x86)},",
            "$env:ProgramW6432)",
            '"7-Zip\\7z.exe"',
            '$env:LOCALAPPDATA "Programs\\7-Zip\\7z.exe"',
            '$env:LOCALAPPDATA "Microsoft\\WinGet\\Links\\7z.exe"',
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, self.body)


class NoTarFallbackTextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.code = code_only(read(SETUP_PS1))
        self.expand = function_body(self.code, "Expand-ComfyArchive")

    def test_tar_is_not_called_for_7z_extraction(self) -> None:
        self.assertNotRegex(self.code, r"(?i)(^|[\s&|(])tar(\.exe)?\s")
        self.assertNotIn("tar.exe", self.code)
        self.assertNotIn("trying tar.exe", read(SETUP_PS1))

    def test_missing_7zip_prints_actionable_error(self) -> None:
        start = self.expand.index(
            "if ($null -eq $sevenZip) {", self.expand.index('"7zip.7zip"')
        )
        missing = self.expand[start:]
        missing = missing[: missing.index("return $false")]
        self.assertIn("Write-Fail", missing)
        self.assertRegex(missing, r"(?i)new (Command Prompt|terminal|PowerShell)")
        self.assertRegex(missing, r"(?i)install 7-Zip")

    def test_7zip_exit_code_is_checked(self) -> None:
        call = self.expand.index("& $sevenZip x $Archive")
        after = self.expand[call:]
        self.assertIn("$extractCode = $LASTEXITCODE", after)
        self.assertRegex(after, r"\$extractCode -ne 0")

    def test_output_switch_quoting(self) -> None:
        # "-o$dir" in double quotes expands the variable and keeps paths with
        # spaces as one argument in Windows PowerShell 5.1.
        self.assertRegex(self.expand, r'"-o\$(parent|outDir)"')
        self.assertNotIn("-o'$", self.expand)


class ArchiveRetentionTextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.code = code_only(read(SETUP_PS1))
        self.block = comfy_install_block(self.code)

    def test_archive_not_deleted_when_extraction_fails(self) -> None:
        else_start = self.block.index("} else {", self.block.index("Expand-ComfyArchive"))
        failure = self.block[else_start:]
        self.assertNotIn("Remove-Item", failure)
        self.assertNotIn("archive was removed", failure)
        self.assertIn("kept", failure)

    def test_archive_removed_only_after_verified_success(self) -> None:
        success_start = self.block.index("if (Expand-ComfyArchive")
        else_start = self.block.index("} else {", success_start)
        success = self.block[success_start:else_start]
        removal = success.index("Remove-Item -LiteralPath $archivePath")
        verify = success.index("if (Test-Path -LiteralPath $ComfyUIMain)")
        self.assertLess(verify, removal)
        self.assertEqual(self.code.count("Remove-Item -LiteralPath $archivePath"), 1)

    def test_expand_does_not_delete_archive(self) -> None:
        expand = function_body(self.code, "Expand-ComfyArchive")
        self.assertNotRegex(expand, r"Remove-Item[^\n]*\$Archive")


class PowerShell51SyntaxTests(unittest.TestCase):
    def test_no_powershell_7_only_syntax_in_changed_functions(self) -> None:
        code = code_only(read(SETUP_PS1))
        for name in ("Get-SevenZip", "Expand-ComfyArchive"):
            body = function_body(code, name)
            with self.subTest(function=name):
                for token in ("&&", "||", "??", "?."):
                    self.assertNotIn(token, body)

    @unittest.skipUnless(PWSH, "pwsh not available")
    def test_pwsh_parser_accepts_setup_script(self) -> None:
        script = (
            "$e=$null; $t=$null; "
            "[void][System.Management.Automation.Language.Parser]::ParseFile("
            f"'{SETUP_PS1}', [ref]$t, [ref]$e); "
            "$e | ForEach-Object { $_.Message }; exit $e.Count"
        )
        result = subprocess.run(
            [PWSH, "-NoProfile", "-Command", script],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def _extract_functions(names: list[str]) -> str:
    code = read(SETUP_PS1)
    return "\n\n".join(function_body(code, name) for name in names)


HARNESS_PREFIX = r"""
$ErrorActionPreference = "Continue"
function Write-Step { param([string]$Message) Write-Output "STEP $Message" }
function Write-Ok { param([string]$Message) Write-Output "OK $Message" }
function Write-Warn { param([string]$Message) Write-Output "WARN $Message" }
function Write-Fail { param([string]$Message) Write-Output "FAIL $Message" }
function Test-CommandExists { param([string]$Name) return ($null -ne (Get-Command $Name -ErrorAction SilentlyContinue)) }
function Install-WithWinget { param([string]$Id, [string]$DisplayName, [string]$Note = "") Write-Output "WINGET $Id" }
"""


@unittest.skipUnless(PWSH, "pwsh not available")
class SevenZipBehaviorTests(unittest.TestCase):
    """Runs the real PowerShell functions from setup.ps1 under pwsh."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="sevenzip-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _fake_exe(self, path: Path, body: str = "#!/bin/sh\nexit 0\n") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
        path.chmod(0o755)
        return path

    def _run(self, script: str, env: dict[str, str]) -> str:
        full_env = dict(os.environ)
        full_env.update(env)
        harness = self.tmp / "harness.ps1"
        harness.write_text(HARNESS_PREFIX + script)
        result = subprocess.run(
            [PWSH, "-NoProfile", "-File", str(harness)],
            capture_output=True, text=True, timeout=120, env=full_env,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def _base_env(self, root: Path) -> dict[str, str]:
        empty = root / "empty-bin"
        empty.mkdir(exist_ok=True)
        return {
            "PATH": str(empty),
            "ProgramFiles": str(root / "pf"),
            "ProgramFiles(x86)": str(root / "pf86"),
            "ProgramW6432": str(root / "pf64"),
            "LOCALAPPDATA": str(root / "local"),
        }

    def _lookup_script(self) -> str:
        funcs = _extract_functions(["Update-SessionPath", "Get-SevenZip"])
        return funcs + '\n$found = Get-SevenZip\nWrite-Output "FOUND=$found"\n'

    def test_finds_7zip_in_each_standard_location(self) -> None:
        locations = {
            "pf": Path("pf") / "7-Zip" / "7z.exe",
            "pf86": Path("pf86") / "7-Zip" / "7z.exe",
            "pf64": Path("pf64") / "7-Zip" / "7z.exe",
            "local-programs": Path("local") / "Programs" / "7-Zip" / "7z.exe",
            "winget-links": Path("local") / "Microsoft" / "WinGet" / "Links" / "7z.exe",
        }
        for label, rel in locations.items():
            with self.subTest(location=label):
                case = self.tmp / label
                case.mkdir()
                exe = self._fake_exe(case / rel)
                out = self._run(self._lookup_script(), self._base_env(case))
                self.assertIn(f"FOUND={exe}", out)

    def test_returns_nothing_when_7zip_is_absent(self) -> None:
        out = self._run(self._lookup_script(), self._base_env(self.tmp))
        self.assertRegex(out, r"FOUND=\s*$")

    def _expand_script(self, archive: Path, dest: Path) -> str:
        funcs = _extract_functions(
            ["Update-SessionPath", "Get-SevenZip", "Test-SamePath", "Expand-ComfyArchive"]
        )
        return (
            funcs
            + f'\n$ok = Expand-ComfyArchive -Archive "{archive}" -Destination "{dest}"\n'
            + 'Write-Output "RESULT=$ok"\n'
        )

    def _layout(self) -> tuple[Path, Path, Path]:
        parent = self.tmp / "home"
        parent.mkdir()
        archive = parent / "ComfyUI_windows_portable_nvidia_cu126.7z"
        archive.write_bytes(b"7z fake archive")
        dest = parent / "ComfyUI_windows_portable"
        return parent, archive, dest

    def test_missing_7zip_does_not_run_tar_and_reports_clearly(self) -> None:
        parent, archive, dest = self._layout()
        marker = self.tmp / "tar-called"
        bin_dir = self.tmp / "bin"
        self._fake_exe(bin_dir / "tar.exe", f"#!/bin/sh\ntouch '{marker}'\nexit 1\n")
        self._fake_exe(bin_dir / "tar", f"#!/bin/sh\ntouch '{marker}'\nexit 1\n")
        env = self._base_env(self.tmp)
        env["PATH"] = str(bin_dir)
        out = self._run(self._expand_script(archive, dest), env)
        self.assertIn("WINGET 7zip.7zip", out)
        self.assertRegex(out, r"RESULT=.*False\s*$")
        self.assertFalse(marker.exists(), "tar must not be used for .7z extraction")
        self.assertRegex(out, r"(?i)new (Command Prompt|terminal|PowerShell)")
        self.assertTrue(archive.exists())

    def _fake_7zip(self, exit_code: int, create_main: bool) -> Path:
        log = self.tmp / "7z-args.log"
        body = "#!/bin/sh\n" + f"printf '%s\\n' \"$@\" > '{log}'\n"
        if create_main:
            body += (
                'for a in "$@"; do case "$a" in -o*) out="${a#-o}";; esac; done\n'
                'mkdir -p "$out/ComfyUI_windows_portable/ComfyUI"\n'
                'echo "# main" > "$out/ComfyUI_windows_portable/ComfyUI/main.py"\n'
            )
        body += f"exit {exit_code}\n"
        return self._fake_exe(self.tmp / "pf64" / "7-Zip" / "7z.exe", body)

    def test_extracts_with_7zip_found_outside_path_without_double_nesting(self) -> None:
        parent, archive, dest = self._layout()
        self._fake_7zip(0, True)
        # 7z.exe is not on PATH, only under ProgramW6432\7-Zip.
        out = self._run(self._expand_script(archive, dest), self._base_env(self.tmp))
        # On Linux, pwsh treats "ComfyUI\\main.py" as a literal file name, so
        # the success check (verified by main.py) only works on Windows.
        if os.name == "nt":
            self.assertRegex(out, r"RESULT=.*True\s*$", out)
            self.assertTrue((dest / "ComfyUI" / "main.py").is_file())
            self.assertFalse((dest / "ComfyUI_windows_portable").exists())
        self.assertNotIn("WINGET", out)
        self.assertIn("Extracting with", out)
        args = (self.tmp / "7z-args.log").read_text().splitlines()
        self.assertEqual(args[0], "x")
        self.assertEqual(args[1], str(archive))
        self.assertEqual(args[2], f"-o{parent}")
        self.assertIn("-y", args)

    def test_7zip_error_exit_code_fails_extraction(self) -> None:
        parent, archive, dest = self._layout()
        self._fake_7zip(2, False)
        out = self._run(self._expand_script(archive, dest), self._base_env(self.tmp))
        self.assertRegex(out, r"RESULT=.*False\s*$")
        self.assertTrue(archive.exists())


if __name__ == "__main__":
    unittest.main()
