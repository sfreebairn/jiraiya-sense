"""Environment verification for Jiraiya Sense (``python -m app.setup_check``).

Checks Python, Git, the NVIDIA GPU, Pascal GPU driver/fusion
support, the Ollama CLI, and the local Ollama
server. Every external dependency (command runner, Python version, Ollama API
fetcher) can be injected, so the checks are easy to test offline on any OS.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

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


def fetch_comfyui_stats(base_url: str) -> Any:
    """GET ComfyUI system stats with a short timeout."""
    import httpx

    response = httpx.get(f"{base_url.rstrip('/')}/system_stats", timeout=HTTP_TIMEOUT)
    response.raise_for_status()
    return response.json()


def check_comfyui(
    comfyui_url: str | None = None,
    fetch_stats: Callable[[str], Any] | None = None,
) -> CheckResult:
    """Check ComfyUI without making its availability a setup failure."""
    if comfyui_url is None:
        comfyui_url = load_settings().comfyui_url
    if fetch_stats is None:
        fetch_stats = fetch_comfyui_stats
    try:
        fetch_stats(comfyui_url)
    except Exception as exc:
        return CheckResult(
            "ComfyUI",
            WARN,
            f"not reachable at {comfyui_url} ({exc}); start ComfyUI and install a checkpoint",
        )
    return CheckResult("ComfyUI", OK, f"running at {comfyui_url}")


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


# Pascal (GTX 10-series) GPUs need NVIDIA driver 570+ for current Ollama builds,
# and Ollama 0.40.23+ crashes on them with
# "CUDA error: too many resources requested for launch" unless CUDA kernel
# fusion is disabled with GGML_CUDA_DISABLE_FUSION=1.
MIN_PASCAL_DRIVER = 570
DISABLE_FUSION_ENV = "GGML_CUDA_DISABLE_FUSION"
PASCAL_GPU_PATTERN = re.compile(
    r"GTX\s*10\d\d|TITAN\s+X\b|TITAN\s+Xp\b|TESLA\s+P\d|QUADRO\s+P\d",
    re.IGNORECASE,
)
DRIVER_VERSION_PATTERN = re.compile(r"^\d+(\.\d+)*$")


def is_pascal_gpu(name: str) -> bool:
    """True if the GPU name looks like an NVIDIA Pascal / GTX 10-series card."""
    return PASCAL_GPU_PATTERN.search(name) is not None


def _driver_major(version: str) -> int | None:
    if not DRIVER_VERSION_PATTERN.match(version):
        return None
    return int(version.split(".", 1)[0])


def check_pascal_compat(
    run_cmd: RunCmd = run_command,
    environ: Mapping[str, str] | None = None,
) -> CheckResult:
    """Check NVIDIA driver and CUDA fusion settings for Pascal / GTX 10-series GPUs.

    ok (skipped) if nvidia-smi is unavailable or reports no NVIDIA GPU, and ok
    for non-Pascal NVIDIA GPUs. For Pascal GPUs, warn if the driver is older
    than 570 or if GGML_CUDA_DISABLE_FUSION is not "1".
    """
    name = "Pascal GPU support"
    if environ is None:
        environ = os.environ
    result = run_cmd(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0 or not lines:
        return CheckResult(
            name,
            OK,
            "skipped: nvidia-smi not available or no NVIDIA GPU detected",
        )
    pascal_gpus: list[tuple[str, str]] = []
    other_gpus: list[str] = []
    for line in lines:
        gpu_name, _, driver = line.partition(",")
        gpu_name = gpu_name.strip()
        driver = driver.strip()
        if is_pascal_gpu(gpu_name):
            pascal_gpus.append((gpu_name, driver))
        else:
            other_gpus.append(gpu_name)
    if not pascal_gpus:
        return CheckResult(
            name, OK, f"not a Pascal / GTX 10-series GPU ({'; '.join(other_gpus)})"
        )
    if all(_driver_major(driver) is None for _, driver in pascal_gpus):
        # The driver version could not be read, so this is not a usable
        # name,driver_version listing; skip rather than guess.
        names = "; ".join(gpu_name for gpu_name, _ in pascal_gpus)
        return CheckResult(
            name, OK, f"skipped: could not read the NVIDIA driver version for {names}"
        )

    problems: list[str] = []
    notes: list[str] = []
    for gpu_name, driver in pascal_gpus:
        major = _driver_major(driver)
        if major is None:
            notes.append(f"{gpu_name}: driver version unknown")
        elif major < MIN_PASCAL_DRIVER:
            problems.append(
                f"{gpu_name}: NVIDIA driver {driver} is older than {MIN_PASCAL_DRIVER}; "
                f"Ollama requires NVIDIA driver {MIN_PASCAL_DRIVER}+ for "
                "GTX 10-series / Pascal GPUs"
            )
        else:
            notes.append(f"{gpu_name}: driver {driver} (>= {MIN_PASCAL_DRIVER})")
    fusion = environ.get(DISABLE_FUSION_ENV)
    if fusion != "1":
        shown = "unset" if fusion is None else f'"{fusion}"'
        problems.append(
            f"{DISABLE_FUSION_ENV} is {shown}; set {DISABLE_FUSION_ENV}=1 to avoid the "
            'Ollama 0.40.23+ crash "CUDA error: too many resources requested for launch" '
            "on Pascal GPUs, then restart Ollama"
        )
    else:
        notes.append(f"{DISABLE_FUSION_ENV}=1")
    if problems:
        return CheckResult(name, WARN, "; ".join(problems + notes))
    return CheckResult(name, OK, "; ".join(notes))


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


def _merge_pascal_result(gpu: CheckResult, pascal: CheckResult) -> CheckResult:
    """Fold the Pascal driver/fusion result into the NVIDIA GPU check.

    Keeps the report layout stable: the Pascal detail is appended only when it
    finds a problem, and the GPU check is downgraded to warn in that case.
    """
    if pascal.status == OK:
        return gpu
    status = FAIL if FAIL in (gpu.status, pascal.status) else WARN
    return CheckResult(gpu.name, status, f"{gpu.detail}; {pascal.detail}")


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
        _merge_pascal_result(check_gpu(run_cmd), check_pascal_compat(run_cmd)),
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
    comfyui_result = check_comfyui()
    label = STATUS_LABELS.get(comfyui_result.status, f"[{comfyui_result.status}]")
    print(f"{label} {comfyui_result.name}  {comfyui_result.detail}")
    return 1 if any(r.status == FAIL for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
