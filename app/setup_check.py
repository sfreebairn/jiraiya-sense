"""Environment verification for Jiraiya Sense (``python -m app.setup_check``).

Checks Python, Git, the NVIDIA GPU, the Ollama CLI, and the local Ollama
server. Every external dependency (command runner, Python version, Ollama API
fetcher) can be injected, so the checks are easy to test offline on any OS.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from app.config import load_settings

MIN_PYTHON = (3, 10)
COMMAND_TIMEOUT = 20.0
HTTP_TIMEOUT = 5.0

OK = "ok"
WARN = "warn"
FAIL = "fail"

STATUS_LABELS = {OK: "[ OK ]", WARN: "[WARN]", FAIL: "[FAIL]"}


@dataclass(frozen=True)
class CommandResult:
    """Outcome of running an external command."""

    returncode: int
    stdout: str = ""
    stderr: str = ""


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one environment check."""

    name: str
    status: str
    detail: str


RunCmd = Callable[[Sequence[str]], CommandResult]
FetchTags = Callable[[str], Any]


def run_command(args: Sequence[str]) -> CommandResult:
    """Run a command and capture its output; missing executables do not raise."""
    try:
        completed = subprocess.run(
            list(args),
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT,
        )
    except FileNotFoundError:
        return CommandResult(127, "", f"{args[0]}: command not found")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return CommandResult(1, "", f"{args[0]}: {exc}")
    return CommandResult(
        completed.returncode, completed.stdout or "", completed.stderr or ""
    )


def fetch_ollama_tags(base_url: str) -> Any:
    """GET {base_url}/api/tags and return the decoded JSON body."""
    import httpx

    response = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=HTTP_TIMEOUT)
    response.raise_for_status()
    return response.json()


def _first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def check_python(version_info: Any = None) -> CheckResult:
    """ok if the Python version is >= 3.10, otherwise fail."""
    if version_info is None:
        version_info = sys.version_info
    major, minor = int(version_info[0]), int(version_info[1])
    full = ".".join(str(part) for part in tuple(version_info)[:3])
    required = f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}"
    if (major, minor) >= MIN_PYTHON:
        return CheckResult("Python", OK, f"Python {full} (>= {required})")
    return CheckResult("Python", FAIL, f"Python {full} found; {required} or newer required")


def check_git(run_cmd: RunCmd = run_command) -> CheckResult:
    """ok if ``git --version`` succeeds, otherwise fail."""
    result = run_cmd(["git", "--version"])
    if result.returncode == 0:
        return CheckResult("Git", OK, _first_line(result.stdout) or "git is installed")
    return CheckResult("Git", FAIL, "git not found; install Git for Windows")


def check_gpu(run_cmd: RunCmd = run_command) -> CheckResult:
    """ok with GPU name and VRAM if nvidia-smi works, otherwise warn."""
    result = run_cmd(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0 or not lines:
        return CheckResult(
            "NVIDIA GPU",
            WARN,
            "nvidia-smi not available; no NVIDIA GPU detected (CPU-only or driver missing)",
        )
    gpus = []
    for line in lines:
        name, _, memory = line.partition(",")
        name = name.strip()
        memory = memory.strip()
        gpus.append(f"{name} ({memory})" if memory else name)
    return CheckResult("NVIDIA GPU", OK, "; ".join(gpus))


def check_ollama_cli(run_cmd: RunCmd = run_command) -> CheckResult:
    """ok if ``ollama --version`` succeeds, otherwise fail."""
    result = run_cmd(["ollama", "--version"])
    if result.returncode == 0:
        detail = _first_line(result.stdout) or _first_line(result.stderr)
        return CheckResult("Ollama CLI", OK, detail or "ollama is installed")
    return CheckResult(
        "Ollama CLI", FAIL, "ollama not found; install Ollama from https://ollama.com"
    )


def check_ollama_server(
    base_url: str = "http://127.0.0.1:11434",
    fetch_tags: FetchTags = fetch_ollama_tags,
) -> CheckResult:
    """ok if Ollama responds with >= 1 model, warn with 0 models, fail if unreachable."""
    name = "Ollama server"
    try:
        data = fetch_tags(base_url)
    except Exception as exc:  # network, HTTP, or JSON errors all mean "not usable"
        return CheckResult(
            name,
            FAIL,
            f"not reachable at {base_url} ({exc.__class__.__name__}: {exc})",
        )
    if not isinstance(data, dict):
        return CheckResult(name, FAIL, f"unexpected response from {base_url}")
    models = data.get("models") or []
    names = [str(m.get("name", "")) for m in models if isinstance(m, dict)]
    if not names:
        return CheckResult(
            name,
            WARN,
            f"running at {base_url}, but no models installed (run: ollama pull <model>)",
        )
    return CheckResult(
        name, OK, f"running at {base_url} with {len(names)} model(s): {', '.join(names)}"
    )


def run_checks(
    run_cmd: RunCmd = run_command,
    version_info: Any = None,
    fetch_tags: FetchTags = fetch_ollama_tags,
    base_url: str | None = None,
) -> list[CheckResult]:
    """Run every environment check and return the results in display order."""
    if base_url is None:
        base_url = load_settings().ollama_base_url
    return [
        check_python(version_info),
        check_git(run_cmd),
        check_gpu(run_cmd),
        check_ollama_cli(run_cmd),
        check_ollama_server(base_url, fetch_tags),
    ]


def format_report(results: Sequence[CheckResult]) -> str:
    """Format check results as a readable multi-line summary."""
    lines = ["Jiraiya Sense environment check", "=" * 31]
    width = max((len(r.name) for r in results), default=0)
    for r in results:
        label = STATUS_LABELS.get(r.status, f"[{r.status}]")
        lines.append(f"{label} {r.name.ljust(width)}  {r.detail}")
    counts = {
        status: sum(1 for r in results if r.status == status)
        for status in (OK, WARN, FAIL)
    }
    lines.append("-" * 31)
    lines.append(
        f"{counts[OK]} ok, {counts[WARN]} warning(s), {counts[FAIL]} failure(s)"
    )
    if counts[FAIL]:
        lines.append("Result: FAIL - fix the failed checks above.")
    elif counts[WARN]:
        lines.append("Result: OK with warnings.")
    else:
        lines.append("Result: OK - environment is ready.")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint. Returns 0 if no check failed, 1 if any check failed."""
    parser = argparse.ArgumentParser(
        prog="python -m app.setup_check",
        description="Verify the local Jiraiya Sense environment.",
    )
    parser.add_argument(
        "--ollama-url",
        default=None,
        help="Ollama base URL (default: OLLAMA_BASE_URL or http://127.0.0.1:11434)",
    )
    args = parser.parse_args(argv)
    results = run_checks(base_url=args.ollama_url)
    print(format_report(results))
    return 1 if any(r.status == FAIL for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
