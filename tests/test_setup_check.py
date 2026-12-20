"""Tests for the environment check and Windows setup scripts.

Stdlib unittest only. Command runners and the Ollama API fetcher are faked,
so these tests run offline on any operating system.
"""

from __future__ import annotations

import contextlib
import io
import re
import unittest
from pathlib import Path
from unittest import mock

from app import setup_check
from app.setup_check import (
    CheckResult,
    CommandResult,
    check_git,
    check_gpu,
    check_ollama_cli,
    check_pascal_compat,
    is_pascal_gpu,
    check_ollama_server,
    check_python,
    format_report,
    main,
    run_checks,
    run_command,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakeRunner:
    """Command runner that returns canned results keyed by executable name."""

    def __init__(self, results: dict[str, CommandResult]) -> None:
        self.results = results
        self.calls: list[list[str]] = []

    def __call__(self, args):
        args = list(args)
        self.calls.append(args)
        return self.results.get(args[0], CommandResult(127, "", "not found"))


def tags_with(*names: str):
    def fetch(base_url: str):
        return {"models": [{"name": n} for n in names]}

    return fetch


def unreachable(base_url: str):
    raise ConnectionError("connection refused")


class CheckPythonTests(unittest.TestCase):
    def test_ok_for_minimum_version(self) -> None:
        result = check_python((3, 10, 0))
        self.assertEqual(result.status, "ok")
        self.assertIn("3.10", result.detail)

    def test_ok_for_newer_version(self) -> None:
        self.assertEqual(check_python((3, 13, 5)).status, "ok")
        self.assertEqual(check_python((4, 0)).status, "ok")

    def test_fail_for_older_version(self) -> None:
        result = check_python((3, 9, 18))
        self.assertEqual(result.status, "fail")
        self.assertIn("3.10", result.detail)

    def test_defaults_to_running_interpreter(self) -> None:
        self.assertEqual(check_python().status, "ok")


class CheckGitTests(unittest.TestCase):
    def test_ok_when_git_runs(self) -> None:
        runner = FakeRunner({"git": CommandResult(0, "git version 2.47.1.windows.1\n")})
        result = check_git(runner)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.detail, "git version 2.47.1.windows.1")
        self.assertEqual(runner.calls, [["git", "--version"]])

    def test_fail_when_git_missing(self) -> None:
        result = check_git(FakeRunner({}))
        self.assertEqual(result.status, "fail")


class CheckGpuTests(unittest.TestCase):
    def test_ok_with_gpu_name_and_vram(self) -> None:
        runner = FakeRunner(
            {"nvidia-smi": CommandResult(0, "NVIDIA GeForce GTX 1080 Ti, 11264 MiB\n")}
        )
        result = check_gpu(runner)
        self.assertEqual(result.status, "ok")
        self.assertIn("GTX 1080 Ti", result.detail)
        self.assertIn("11264 MiB", result.detail)
        self.assertEqual(
            runner.calls,
            [["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]],
        )

    def test_warn_when_nvidia_smi_missing(self) -> None:
        result = check_gpu(FakeRunner({}))
        self.assertEqual(result.status, "warn")

    def test_warn_when_nvidia_smi_fails(self) -> None:
        runner = FakeRunner({"nvidia-smi": CommandResult(9, "", "driver error")})
        self.assertEqual(check_gpu(runner).status, "warn")


class CheckOllamaCliTests(unittest.TestCase):
    def test_ok_when_ollama_runs(self) -> None:
        runner = FakeRunner({"ollama": CommandResult(0, "ollama version is 0.5.7\n")})
        result = check_ollama_cli(runner)
        self.assertEqual(result.status, "ok")
        self.assertIn("0.5.7", result.detail)
        self.assertEqual(runner.calls, [["ollama", "--version"]])

    def test_ok_uses_stderr_when_stdout_empty(self) -> None:
        runner = FakeRunner({"ollama": CommandResult(0, "", "ollama version is 0.5.7\n")})
        self.assertIn("0.5.7", check_ollama_cli(runner).detail)

    def test_fail_when_ollama_missing(self) -> None:
        self.assertEqual(check_ollama_cli(FakeRunner({})).status, "fail")


class CheckOllamaServerTests(unittest.TestCase):
    def test_ok_when_models_installed(self) -> None:
        result = check_ollama_server("http://127.0.0.1:11434", tags_with("a:latest", "b"))
        self.assertEqual(result.status, "ok")
        self.assertIn("2 model(s)", result.detail)
        self.assertIn("a:latest", result.detail)

    def test_warn_when_no_models_installed(self) -> None:
        self.assertEqual(
            check_ollama_server("http://127.0.0.1:11434", tags_with()).status, "warn"
        )
        fetch_empty = lambda base_url: {}  # noqa: E731
        self.assertEqual(
            check_ollama_server("http://127.0.0.1:11434", fetch_empty).status, "warn"
        )

    def test_fail_when_unreachable(self) -> None:
        result = check_ollama_server("http://127.0.0.1:11434", unreachable)
        self.assertEqual(result.status, "fail")
        self.assertIn("127.0.0.1:11434", result.detail)

    def test_fail_on_unexpected_response(self) -> None:
        self.assertEqual(
            check_ollama_server("http://127.0.0.1:11434", lambda url: ["bad"]).status,
            "fail",
        )

    def test_passes_base_url_to_fetcher(self) -> None:
        seen = []

        def fetch(base_url: str):
            seen.append(base_url)
            return {"models": [{"name": "x"}]}

        check_ollama_server("http://localhost:1234", fetch)
        self.assertEqual(seen, ["http://localhost:1234"])


class RunCommandTests(unittest.TestCase):
    def test_captures_output(self) -> None:
        import sys

        result = run_command([sys.executable, "-c", "print('hello')"])
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), "hello")

    def test_missing_executable_does_not_raise(self) -> None:
        result = run_command(["definitely-not-a-real-command-jiraiya"])
        self.assertNotEqual(result.returncode, 0)


class RunChecksTests(unittest.TestCase):
    def healthy_runner(self) -> FakeRunner:
        return FakeRunner(
            {
                "git": CommandResult(0, "git version 2.47.1\n"),
                "nvidia-smi": CommandResult(0, "NVIDIA GeForce GTX 1080 Ti, 11264 MiB\n"),
                "ollama": CommandResult(0, "ollama version is 0.5.7\n"),
            }
        )

    def test_returns_all_checks_in_order(self) -> None:
        results = run_checks(
            run_cmd=self.healthy_runner(),
            version_info=(3, 12, 0),
            fetch_tags=tags_with("model:latest"),
            base_url="http://127.0.0.1:11434",
        )
        self.assertEqual(
            [r.name for r in results],
            ["Python", "Git", "NVIDIA GPU", "Ollama CLI", "Ollama server"],
        )
        self.assertTrue(all(isinstance(r, CheckResult) for r in results))
        self.assertEqual([r.status for r in results], ["ok"] * 5)

    def test_reports_failures_and_warnings(self) -> None:
        results = run_checks(
            run_cmd=FakeRunner({}),
            version_info=(3, 8, 0),
            fetch_tags=unreachable,
            base_url="http://127.0.0.1:11434",
        )
        statuses = {r.name: r.status for r in results}
        self.assertEqual(statuses["Python"], "fail")
        self.assertEqual(statuses["Git"], "fail")
        self.assertEqual(statuses["NVIDIA GPU"], "warn")
        self.assertEqual(statuses["Ollama CLI"], "fail")
        self.assertEqual(statuses["Ollama server"], "fail")


class FormatReportTests(unittest.TestCase):
    def test_includes_each_result_and_summary(self) -> None:
        report = format_report(
            [
                CheckResult("Python", "ok", "Python 3.12.0"),
                CheckResult("NVIDIA GPU", "warn", "not found"),
                CheckResult("Git", "fail", "missing"),
            ]
        )
        self.assertIn("[ OK ]", report)
        self.assertIn("[WARN]", report)
        self.assertIn("[FAIL]", report)
        self.assertIn("Python 3.12.0", report)
        self.assertIn("1 ok, 1 warning(s), 1 failure(s)", report)
        self.assertIn("FAIL", report.splitlines()[-1])

    def test_all_ok_summary(self) -> None:
        report = format_report([CheckResult("Python", "ok", "fine")])
        self.assertIn("ready", report.splitlines()[-1])


class MainTests(unittest.TestCase):
    def run_main(self, results: list[CheckResult]) -> tuple[int, str]:
        out = io.StringIO()
        with mock.patch.object(setup_check, "run_checks", return_value=results):
            with contextlib.redirect_stdout(out):
                code = main([])
        return code, out.getvalue()

    def test_returns_zero_when_no_failures(self) -> None:
        code, output = self.run_main(
            [CheckResult("Python", "ok", "fine"), CheckResult("NVIDIA GPU", "warn", "n/a")]
        )
        self.assertEqual(code, 0)
        self.assertIn("Python", output)

    def test_returns_one_when_any_failure(self) -> None:
        code, _ = self.run_main(
            [CheckResult("Python", "ok", "fine"), CheckResult("Git", "fail", "missing")]
        )
        self.assertEqual(code, 1)

    def test_passes_ollama_url_argument(self) -> None:
        with mock.patch.object(setup_check, "run_checks", return_value=[]) as rc:
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--ollama-url", "http://localhost:9999"])
        rc.assert_called_once_with(base_url="http://localhost:9999")


class CheckPascalCompatTests(unittest.TestCase):
    """Pascal / GTX 10-series driver and GGML_CUDA_DISABLE_FUSION checks."""

    QUERY = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]

    def run_check(self, output: str, environ: dict[str, str], returncode: int = 0):
        runner = FakeRunner({"nvidia-smi": CommandResult(returncode, output)})
        return check_pascal_compat(runner, environ), runner

    def test_warns_for_pascal_with_driver_older_than_570(self) -> None:
        result, runner = self.run_check(
            "NVIDIA GeForce GTX 1080 Ti, 560.94\n",
            {"GGML_CUDA_DISABLE_FUSION": "1"},
        )
        self.assertEqual(result.status, "warn")
        self.assertIn("560.94", result.detail)
        self.assertIn("570", result.detail)
        self.assertIn("GTX 10-series / Pascal", result.detail)
        self.assertEqual(runner.calls, [self.QUERY])

    def test_ok_for_pascal_with_driver_570_plus_and_fusion_disabled(self) -> None:
        for driver in ("570.00", "582.78"):
            with self.subTest(driver=driver):
                result, _ = self.run_check(
                    f"NVIDIA GeForce GTX 1080 Ti, {driver}\n",
                    {"GGML_CUDA_DISABLE_FUSION": "1"},
                )
                self.assertEqual(result.status, "ok")
                self.assertIn("GTX 1080 Ti", result.detail)

    def test_warns_for_pascal_when_disable_fusion_missing(self) -> None:
        for environ in ({}, {"GGML_CUDA_DISABLE_FUSION": "0"}):
            with self.subTest(environ=environ):
                result, _ = self.run_check(
                    "NVIDIA GeForce GTX 1080 Ti, 582.78\n", environ
                )
                self.assertEqual(result.status, "warn")
                self.assertIn("GGML_CUDA_DISABLE_FUSION=1", result.detail)

    def test_warns_for_pascal_with_old_driver_and_missing_fusion(self) -> None:
        result, _ = self.run_check("NVIDIA GeForce GTX 1070, 560.94\n", {})
        self.assertEqual(result.status, "warn")
        self.assertIn("570", result.detail)
        self.assertIn("GGML_CUDA_DISABLE_FUSION=1", result.detail)

    def test_recognizes_other_pascal_gpu_names(self) -> None:
        for name in (
            "NVIDIA GeForce GTX 1050",
            "NVIDIA TITAN X",
            "NVIDIA TITAN Xp",
            "Tesla P100-PCIE-16GB",
            "Quadro P2000",
        ):
            with self.subTest(name=name):
                self.assertTrue(is_pascal_gpu(name))

    def test_non_pascal_gpu_with_old_driver_is_not_flagged(self) -> None:
        for name in ("NVIDIA GeForce RTX 4090", "NVIDIA GeForce GTX 1650", "NVIDIA TITAN RTX"):
            with self.subTest(name=name):
                self.assertFalse(is_pascal_gpu(name))
                result, _ = self.run_check(f"{name}, 560.94\n", {})
                self.assertEqual(result.status, "ok")
                self.assertNotIn("GGML_CUDA_DISABLE_FUSION", result.detail)

    def test_skips_when_nvidia_smi_missing(self) -> None:
        result = check_pascal_compat(FakeRunner({}), {})
        self.assertEqual(result.status, "ok")
        self.assertIn("skipped", result.detail)

    def test_skips_when_nvidia_smi_fails_or_reports_nothing(self) -> None:
        result, _ = self.run_check("", {}, returncode=9)
        self.assertEqual(result.status, "ok")
        result, _ = self.run_check("\n", {})
        self.assertEqual(result.status, "ok")

    def test_defaults_to_process_environment(self) -> None:
        runner = FakeRunner(
            {"nvidia-smi": CommandResult(0, "NVIDIA GeForce GTX 1080 Ti, 582.78\n")}
        )
        with mock.patch.dict("os.environ", {"GGML_CUDA_DISABLE_FUSION": "1"}):
            self.assertEqual(check_pascal_compat(runner).status, "ok")
        with mock.patch.dict("os.environ", {}):
            import os

            os.environ.pop("GGML_CUDA_DISABLE_FUSION", None)
            self.assertEqual(check_pascal_compat(runner).status, "warn")

    def test_run_checks_reports_pascal_problem_in_gpu_check(self) -> None:
        runner = FakeRunner(
            {
                "git": CommandResult(0, "git version 2.47.1\n"),
                "nvidia-smi": CommandResult(0, "NVIDIA GeForce GTX 1080 Ti, 560.94\n"),
                "ollama": CommandResult(0, "ollama version is 0.40.25\n"),
            }
        )
        with mock.patch.dict("os.environ", {"GGML_CUDA_DISABLE_FUSION": "1"}):
            results = run_checks(
                run_cmd=runner,
                version_info=(3, 12, 0),
                fetch_tags=tags_with("model:latest"),
                base_url="http://127.0.0.1:11434",
            )
        gpu = {r.name: r for r in results}["NVIDIA GPU"]
        self.assertEqual(gpu.status, "warn")
        self.assertIn("570", gpu.detail)


class SetupScriptPascalTests(unittest.TestCase):
    def test_setup_ps1_sets_disable_fusion_for_pascal_gpus(self) -> None:
        text = (REPO_ROOT / "scripts" / "setup.ps1").read_text(encoding="utf-8-sig")
        self.assertIn("--query-gpu=name,driver_version", text)
        self.assertIn(
            '[Environment]::SetEnvironmentVariable("GGML_CUDA_DISABLE_FUSION", "1", "User")',
            text,
        )
        self.assertIn('$env:GGML_CUDA_DISABLE_FUSION = "1"', text)
        self.assertIn("570", text)


class SetupScriptSmokeTests(unittest.TestCase):
    def test_setup_bat_exists_and_calls_setup_ps1(self) -> None:
        bat = REPO_ROOT / "setup.bat"
        self.assertTrue(bat.is_file(), "setup.bat is missing")
        text = bat.read_text(encoding="utf-8", errors="replace").lower()
        self.assertIn("powershell", text)
        self.assertIn("-executionpolicy bypass", text)
        self.assertIn("scripts\\setup.ps1", text.replace("/", "\\"))
        self.assertIn("%*", text)

    def test_setup_ps1_exists_with_parameters(self) -> None:
        ps1 = REPO_ROOT / "scripts" / "setup.ps1"
        self.assertTrue(ps1.is_file(), "scripts/setup.ps1 is missing")
        text = ps1.read_text(encoding="utf-8-sig")
        self.assertIn("[string]$DefaultModel", text)
        self.assertIn("hf.co/bartowski/MN-12B-Mag-Mell-R1-GGUF:Q4_K_M", text)
        self.assertIn("[switch]$SkipModelPull", text)

    def test_setup_ps1_avoids_powershell_7_only_syntax(self) -> None:
        text = (REPO_ROOT / "scripts" / "setup.ps1").read_text(encoding="utf-8-sig")
        code_lines = [
            line for line in text.splitlines() if not line.lstrip().startswith("#")
        ]
        code = "\n".join(code_lines)
        self.assertNotIn("&&", code, "PS7-only '&&' found")
        self.assertNotIn("||", code, "PS7-only '||' found")
        self.assertNotIn("??", code, "PS7-only '??' found")
        self.assertIsNone(
            re.search(r"\?\.", code),
            "PS7-only '?.' found",
        )

    def test_setup_ps1_runs_expected_steps(self) -> None:
        text = (REPO_ROOT / "scripts" / "setup.ps1").read_text(encoding="utf-8-sig")
        for expected in (
            "Git.Git",
            "Python.Python.3.12",
            "Ollama.Ollama",
            "requirements.txt",
            "nvidia-smi",
            "ollama pull",
            "app.setup_check",
            "unittest discover -s tests",
            "Get-NetIPAddress",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, text)



    def test_setup_ps1_preserves_live_download_progress(self) -> None:
        setup_ps1 = Path(__file__).resolve().parent.parent / "scripts" / "setup.ps1"
        text = setup_ps1.read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if "winget" in stripped or "ollama pull" in stripped or "pip install" in stripped:
                self.assertNotIn("Out-Host", stripped)


if __name__ == "__main__":
    unittest.main()
