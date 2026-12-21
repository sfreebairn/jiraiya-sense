<#
.SYNOPSIS
    Jiraiya Sense Windows setup and environment verification.

.DESCRIPTION
    Checks and installs Git, Python 3.10+, the local .venv and requirements,
    reports the NVIDIA GPU, checks and installs Ollama, pulls a default
    roleplay model if none is installed, installs ComfyUI (Windows portable,
    cu126 build for GTX 10-series / Pascal GPUs) and the default unfiltered
    SDXL checkpoint, then runs the environment check and the test suite.
    Written for Windows PowerShell 5.1.

.EXAMPLE
    .\setup.bat
    .\setup.bat -SkipModelPull
    .\setup.bat -DefaultModel "llama3:8b"
    .\setup.bat -SkipComfyUI
    .\setup.bat -SkipIpAdapter
    .\setup.bat -ComfyUIPath "D:\AI\ComfyUI_windows_portable"
#>
[CmdletBinding()]
param(
    [string]$DefaultModel = "hf.co/bartowski/MN-12B-Mag-Mell-R1-GGUF:Q4_K_M",
    [switch]$SkipModelPull,
    [switch]$SkipComfyUI,
    [switch]$SkipIpAdapter,
    [string]$ComfyUIPath = "",
    [string]$CheckpointUrl = "https://huggingface.co/shootstuff/LUSTIFY-v2.0/resolve/main/lustifySDXLNSFWSFW_v20.safetensors",
    [string]$CheckpointFile = "lustifySDXLNSFWSFW_v20.safetensors"
)

$ErrorActionPreference = "Continue"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$OllamaUrl = "http://127.0.0.1:11434"
$MinPythonMajor = 3
$MinPythonMinor = 10
$Problems = @()

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Write-Ok {
    param([string]$Message)
    Write-Host "    [ OK ] $Message" -ForegroundColor Green
}

function Write-Warn {
    param([string]$Message)
    Write-Host "    [WARN] $Message" -ForegroundColor Yellow
}

function Write-Fail {
    param([string]$Message)
    Write-Host "    [FAIL] $Message" -ForegroundColor Red
}

function Update-SessionPath {
    # Reload PATH from the registry so tools installed by winget are found
    # right away, without opening a new terminal or rebooting.
    $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $parts = @()
    if ($machinePath) { $parts += $machinePath }
    if ($userPath) { $parts += $userPath }
    if ($parts.Count -gt 0) {
        $env:Path = ($parts -join ";")
    }
    # Per-user installs sometimes live in these folders.
    $extraDirs = @()
    if ($env:LOCALAPPDATA) {
        $extraDirs += (Join-Path $env:LOCALAPPDATA "Programs\Ollama")
    }
    if ($env:ProgramFiles) {
        $extraDirs += (Join-Path $env:ProgramFiles "Git\cmd")
    }
    foreach ($dir in $extraDirs) {
        if ($dir -and (Test-Path $dir) -and (($env:Path -split ";") -notcontains $dir)) {
            $env:Path = "$env:Path;$dir"
        }
    }
}

function Test-CommandExists {
    param([string]$Name)
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    return ($null -ne $cmd)
}

function Test-Winget {
    if (Test-CommandExists "winget") {
        return $true
    }
    Write-Fail "winget is not available. Install 'App Installer' from the Microsoft Store, then run setup again."
    return $false
}

function Install-WithWinget {
    param(
        [string]$Id,
        [string]$DisplayName,
        [string]$Note = ""
    )
    if (-not (Test-Winget)) {
        return
    }
    Write-Host "    Installing $DisplayName with winget ($Id)..."
    if ($Note) {
        Write-Host "    $Note" -ForegroundColor DarkGray
    }
    # Run winget directly on the console (not piped through Out-Host) so its live download progress bar renders.
    $wingetArgs = @(
        "install", "--id", $Id, "-e", "--source", "winget",
        "--accept-package-agreements", "--accept-source-agreements"
    )
    $proc = Start-Process -FilePath "winget" -ArgumentList $wingetArgs -NoNewWindow -Wait -PassThru
    $code = $proc.ExitCode
    Update-SessionPath
    if ($code -ne 0) {
        Write-Warn "winget exited with code $code for $DisplayName."
    }
}

function Get-PythonLauncher {
    # Returns @{ Exe = "..."; Args = @("...") } for a real Python >= 3.10,
    # or $null. Skips the Microsoft Store app-execution-alias stub in
    # %LOCALAPPDATA%\Microsoft\WindowsApps, which is not a real Python.
    $candidates = @(
        @{ Exe = "py"; Args = @("-3") },
        @{ Exe = "python"; Args = @() },
        @{ Exe = "python3"; Args = @() }
    )
    foreach ($candidate in $candidates) {
        $commands = @(Get-Command $candidate.Exe -All -ErrorAction SilentlyContinue)
        foreach ($command in $commands) {
            if ($command.CommandType -ne "Application") { continue }
            if ($command.Source -and $command.Source -like "*\WindowsApps\*") { continue }
            $versionArgs = @($candidate.Args) + @("-c", "import sys; print('%d.%d' % sys.version_info[:2])")
            try {
                $output = & $command.Source @versionArgs 2>$null
            } catch {
                continue
            }
            if ($LASTEXITCODE -ne 0 -or -not $output) { continue }
            $text = ([string]($output | Select-Object -First 1)).Trim()
            if ($text -notmatch "^(\d+)\.(\d+)$") { continue }
            $major = [int]$Matches[1]
            $minor = [int]$Matches[2]
            $newEnough = ($major -gt $MinPythonMajor) -or (($major -eq $MinPythonMajor) -and ($minor -ge $MinPythonMinor))
            if ($newEnough) {
                return @{ Exe = $command.Source; Args = @($candidate.Args); Version = $text }
            }
            Write-Warn "Found Python $text at $($command.Source), but 3.10 or newer is required."
        }
    }
    return $null
}

function Get-OllamaTags {
    try {
        return Invoke-RestMethod -Uri "$OllamaUrl/api/tags" -Method Get -TimeoutSec 5 -ErrorAction Stop
    } catch {
        return $null
    }
}

function Get-LanIPv4 {
    $ip = $null
    try {
        $addresses = @(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Stop |
            Where-Object {
                $_.IPAddress -notlike "127.*" -and
                $_.IPAddress -notlike "169.254.*" -and
                $_.PrefixOrigin -ne "WellKnown"
            })
        # Prefer addresses on interfaces that have a default gateway.
        $gatewayIndexes = @()
        try {
            $gatewayIndexes = @(Get-NetRoute -DestinationPrefix "0.0.0.0/0" -ErrorAction Stop |
                Select-Object -ExpandProperty InterfaceIndex)
        } catch {
            $gatewayIndexes = @()
        }
        $preferred = @($addresses | Where-Object { $gatewayIndexes -contains $_.InterfaceIndex })
        if ($preferred.Count -gt 0) {
            $ip = $preferred[0].IPAddress
        } elseif ($addresses.Count -gt 0) {
            $ip = $addresses[0].IPAddress
        }
    } catch {
        $ip = $null
    }
    if (-not $ip) {
        try {
            $lines = @(ipconfig | Select-String -Pattern "IPv4")
            foreach ($line in $lines) {
                if ($line.Line -match "(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})") {
                    $candidate = $Matches[1]
                    if ($candidate -notlike "127.*" -and $candidate -notlike "169.254.*") {
                        $ip = $candidate
                        break
                    }
                }
            }
        } catch {
            $ip = $null
        }
    }
    return $ip
}


function Save-RemoteFile {
    # Downloads Url to Destination with curl.exe (resume + live progress).
    # Data goes to "<Destination>.part" and is renamed only after curl
    # succeeds, so an interrupted download resumes on the next run instead of
    # leaving a corrupt final file. Returns $true when Destination exists.
    param(
        [string]$Url,
        [string]$Destination,
        [string]$DisplayName
    )
    if (Test-Path -LiteralPath $Destination) {
        Write-Ok "$DisplayName already downloaded: $Destination"
        return $true
    }
    $curl = Get-Command "curl.exe" -ErrorAction SilentlyContinue
    if ($null -eq $curl) {
        Write-Fail "curl.exe was not found. It is included with Windows 10/11 and is needed to download $DisplayName."
        return $false
    }
    $part = "$Destination.part"
    $destDir = Split-Path -Parent $Destination
    if ($destDir -and -not (Test-Path -LiteralPath $destDir)) {
        New-Item -ItemType Directory -Path $destDir -Force | Out-Null
    }
    if (Test-Path -LiteralPath $part) {
        Write-Host "    Resuming partial download of $DisplayName..."
    } else {
        Write-Host "    Downloading $DisplayName..."
    }
    Write-Host "    $Url" -ForegroundColor DarkGray
    # Call curl.exe directly (not piped) so its live progress meter renders.
    & $curl.Source -L --fail --retry 3 -C - -o $part $Url
    $code = $LASTEXITCODE
    if ($code -eq 33 -and (Test-Path -LiteralPath $part)) {
        # Exit code 33: the server refused the resume range. If the .part file
        # is already complete (same size as the remote file), keep it.
        # Otherwise start the download again from the beginning.
        $remoteSize = Get-RemoteFileSize -Url $Url
        $partSize = (Get-Item -LiteralPath $part).Length
        if ($remoteSize -gt 0 -and $partSize -eq $remoteSize) {
            $code = 0
        } else {
            Write-Warn "Could not resume the partial download of $DisplayName; downloading it again from the start."
            Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue
            & $curl.Source -L --fail --retry 3 -o $part $Url
            $code = $LASTEXITCODE
        }
    }
    if ($code -ne 0) {
        Write-Fail "Download of $DisplayName failed (curl exit code $code). Run setup again to resume."
        return $false
    }
    if (-not (Test-Path -LiteralPath $part)) {
        Write-Fail "Download of $DisplayName finished, but $part is missing."
        return $false
    }
    Move-Item -LiteralPath $part -Destination $Destination -Force
    Write-Ok "Downloaded $DisplayName."
    return $true
}

function Get-RemoteFileSize {
    param([string]$Url)
    try {
        $headers = @(& curl.exe -sI -L --fail $Url 2>$null)
        $size = [int64]0
        foreach ($line in $headers) {
            if (([string]$line) -match "^\s*Content-Length:\s*(\d+)") {
                $size = [int64]$Matches[1]
            }
        }
        return $size
    } catch {
        return 0
    }
}

function Get-SevenZip {
    # Returns the path to 7z.exe, or $null.
    # winget's 7-Zip installer does not add 7-Zip to PATH, and an already
    # running terminal keeps its old PATH anyway, so also look in the 7-Zip
    # registry keys, the standard install folders, and the WinGet links folder.
    Update-SessionPath

    foreach ($name in @("7z.exe", "7z")) {
        $commands = @(Get-Command $name -All -ErrorAction SilentlyContinue)
        foreach ($cmd in $commands) {
            if ($cmd.CommandType -ne "Application") { continue }
            if ($cmd.Source -and (Test-Path -LiteralPath $cmd.Source -PathType Leaf)) {
                return $cmd.Source
            }
        }
    }

    $candidates = @()

    # Registry: 7-Zip records its install folder in Path / Path64.
    $regKeys = @(
        "HKLM:\SOFTWARE\7-Zip",
        "HKLM:\SOFTWARE\WOW6432Node\7-Zip",
        "HKCU:\SOFTWARE\7-Zip"
    )
    foreach ($key in $regKeys) {
        foreach ($valueName in @("Path64", "Path")) {
            try {
                $item = Get-ItemProperty -LiteralPath $key -Name $valueName -ErrorAction SilentlyContinue
            } catch {
                $item = $null
            }
            if ($null -eq $item) { continue }
            $dir = $item.$valueName
            if ($dir) {
                $dir = ([string]$dir).Trim().Trim('"')
                if ($dir) {
                    $candidates += (Join-Path $dir "7z.exe")
                }
            }
        }
    }

    # Standard install folders. ProgramW6432 is the real 64-bit Program Files
    # even when setup runs in 32-bit PowerShell.
    $roots = @($env:ProgramFiles, ${env:ProgramFiles(x86)}, $env:ProgramW6432)
    foreach ($root in $roots) {
        if ($root) {
            $candidates += (Join-Path $root "7-Zip\7z.exe")
        }
    }
    if ($env:LOCALAPPDATA) {
        $candidates += (Join-Path $env:LOCALAPPDATA "Programs\7-Zip\7z.exe")
        $candidates += (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links\7z.exe")
    }

    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            return $candidate
        }
    }
    return $null
}

function Test-SamePath {
    param([string]$Left, [string]$Right)
    try {
        $a = [System.IO.Path]::GetFullPath($Left).TrimEnd("\")
        $b = [System.IO.Path]::GetFullPath($Right).TrimEnd("\")
        return ($a -ieq $b)
    } catch {
        return ($Left -ieq $Right)
    }
}

function Expand-ComfyArchive {
    # Extracts the ComfyUI portable .7z so that ComfyUI\main.py ends up at
    # "<ComfyUIPath>\ComfyUI\main.py". The archive contains a top-level
    # "ComfyUI_windows_portable" folder, so it is extracted into the parent
    # folder of ComfyUIPath and moved into place when ComfyUIPath has a
    # different name. Returns $true on success.
    param(
        [string]$Archive,
        [string]$Destination
    )
    $parent = Split-Path -Parent $Destination
    if (-not $parent) {
        Write-Fail "ComfyUI path must not be a drive root: $Destination"
        return $false
    }
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }

    $sevenZip = Get-SevenZip
    if ($null -eq $sevenZip) {
        Write-Warn "7-Zip not found."
        Install-WithWinget -Id "7zip.7zip" -DisplayName "7-Zip" -Note "(Needed to extract the ComfyUI .7z archive.)"
        $sevenZip = Get-SevenZip
    }

    if ($null -eq $sevenZip) {
        # Windows tar.exe (bsdtar) cannot read LZMA2 .7z archives
        # ("tar.exe: LZMA codec is unsupported"), so do not fall back to it.
        Write-Fail "7-Zip (7z.exe) was not found, even after trying to install it with winget."
        Write-Fail "7-Zip is required to extract $Archive."
        Write-Host "    Install 7-Zip from https://www.7-zip.org/ (or run: winget install -e --id 7zip.7zip)," -ForegroundColor Yellow
        Write-Host "    then close this window, open a new Command Prompt, and run .\setup.bat again." -ForegroundColor Yellow
        Write-Host "    The downloaded archive is kept, so setup will not download it again." -ForegroundColor Yellow
        return $false
    }

    # 7-Zip's -o switch takes the folder directly after -o. Drop a trailing
    # backslash (e.g. "D:\\") so it cannot escape a closing quote.
    $outDir = $parent
    if ($outDir.Length -gt 3) {
        $outDir = $outDir.TrimEnd("\")
    }
    Write-Host "    Extracting with $sevenZip (about 2 GB compressed; this can take a few minutes)..."
    & $sevenZip x $Archive "-o$outDir" -y
    $extractCode = $LASTEXITCODE
    # 7-Zip exit codes: 0 = OK, 1 = warning (checked below via main.py), 2+ = error.
    if ($extractCode -ne 0 -and $extractCode -ne 1) {
        Write-Fail "Extracting $Archive failed (7-Zip exit code $extractCode)."
        return $false
    }
    if ($extractCode -eq 1) {
        Write-Warn "7-Zip reported a warning (exit code 1); checking the extracted files."
    }

    $mainPy = Join-Path $Destination "ComfyUI\main.py"
    if (-not (Test-Path -LiteralPath $mainPy)) {
        $extracted = Join-Path $parent "ComfyUI_windows_portable"
        $extractedMain = Join-Path $extracted "ComfyUI\main.py"
        if ((Test-Path -LiteralPath $extractedMain) -and -not (Test-SamePath $extracted $Destination)) {
            if (Test-Path -LiteralPath $Destination) {
                $children = @(Get-ChildItem -LiteralPath $Destination -Force -ErrorAction SilentlyContinue)
                if ($children.Count -eq 0) {
                    Remove-Item -LiteralPath $Destination -Force
                } else {
                    Write-Fail "$Destination already exists and is not empty, so the extracted ComfyUI cannot be moved there."
                    return $false
                }
            }
            Move-Item -LiteralPath $extracted -Destination $Destination
        }
    }

    # Safety net: never leave a double-nested ComfyUI_windows_portable folder.
    $nested = Join-Path $Destination "ComfyUI_windows_portable"
    if (-not (Test-Path -LiteralPath $mainPy) -and (Test-Path -LiteralPath (Join-Path $nested "ComfyUI\main.py"))) {
        foreach ($item in @(Get-ChildItem -LiteralPath $nested -Force)) {
            Move-Item -LiteralPath $item.FullName -Destination $Destination -Force
        }
        Remove-Item -LiteralPath $nested -Recurse -Force
    }

    if (Test-Path -LiteralPath $mainPy) {
        return $true
    }
    Write-Fail "Extraction finished, but $mainPy was not found."
    return $false
}

Set-Location $RepoRoot
Write-Host "Jiraiya Sense setup" -ForegroundColor Magenta
Write-Host "Project folder: $RepoRoot"
Update-SessionPath

# ---------------------------------------------------------------------------
Write-Step "Step 1/8: Git"
if (Test-CommandExists "git") {
    Write-Ok (& git --version)
} else {
    Write-Warn "Git not found."
    Install-WithWinget -Id "Git.Git" -DisplayName "Git" -Note "(Downloading Git installer; live progress appears below.)"
    if (Test-CommandExists "git") {
        Write-Ok (& git --version)
    } else {
        Write-Fail "Git is still not available. Install it from https://git-scm.com/download/win"
        $Problems += "Git"
    }
}

# ---------------------------------------------------------------------------
Write-Step "Step 2/8: Python 3.10 or newer"
$python = Get-PythonLauncher
if ($null -eq $python) {
    Write-Warn "Python 3.10+ not found."
    Install-WithWinget -Id "Python.Python.3.12" -DisplayName "Python 3.12" -Note "(Downloading Python 3.12; live progress appears below.)"
    $python = Get-PythonLauncher
}
if ($null -ne $python) {
    Write-Ok "Python $($python.Version) at $($python.Exe)"
} else {
    Write-Fail "Python 3.10+ is still not available. Install it from https://www.python.org/downloads/windows/"
    $Problems += "Python"
}

# ---------------------------------------------------------------------------
Write-Step "Step 3/8: Virtual environment and dependencies"
if ($null -eq $python -and -not (Test-Path $VenvPython)) {
    Write-Fail "Skipping .venv setup because Python 3.10+ is missing."
    $Problems += ".venv"
} else {
    if (Test-Path $VenvPython) {
        Write-Ok ".venv already exists."
    } else {
        Write-Host "    Creating .venv..."
        $venvArgs = @($python.Args) + @("-m", "venv", $VenvDir)
        & $python.Exe @venvArgs | Out-Host
        if (Test-Path $VenvPython) {
            Write-Ok "Created .venv."
        } else {
            Write-Fail "Could not create .venv."
            $Problems += ".venv"
        }
    }
    if (Test-Path $VenvPython) {
        Write-Host "    Upgrading pip and installing requirements.txt..."
        & $VenvPython -m pip install --upgrade pip --disable-pip-version-check
        & $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements.txt") --disable-pip-version-check
        if ($LASTEXITCODE -eq 0) {
            Write-Ok "Dependencies installed."
        } else {
            Write-Fail "pip install -r requirements.txt failed (exit code $LASTEXITCODE)."
            $Problems += "requirements"
        }
    }
}

# ---------------------------------------------------------------------------
Write-Step "Step 4/8: NVIDIA GPU"
$nvidiaSmi = $null
$smiCommand = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
if ($null -ne $smiCommand) {
    $nvidiaSmi = $smiCommand.Source
} else {
    if ($env:ProgramFiles) {
        $smiPath = Join-Path $env:ProgramFiles "NVIDIA Corporation\NVSMI\nvidia-smi.exe"
        if (Test-Path $smiPath) {
            $nvidiaSmi = $smiPath
        }
    }
}
if ($null -ne $nvidiaSmi) {
    $gpuInfo = & $nvidiaSmi --query-gpu=name,memory.total --format=csv,noheader 2>$null
    $printed = $false
    if ($LASTEXITCODE -eq 0 -and $gpuInfo) {
        foreach ($line in @($gpuInfo)) {
            if ($line) {
                Write-Ok ([string]$line).Trim()
                $printed = $true
            }
        }
    }
    if (-not $printed) {
        Write-Warn "nvidia-smi did not report a GPU. Check the NVIDIA driver."
    }
} else {
    Write-Warn "nvidia-smi not found. No NVIDIA GPU detected, or the NVIDIA driver is not installed."
}

# Pascal / GTX 10-series GPUs: Ollama 0.40.23+ crashes with
# "CUDA error: too many resources requested for launch" unless CUDA kernel
# fusion is disabled, and current Ollama builds need NVIDIA driver 570+.
if ($null -ne $nvidiaSmi) {
    $pascalPattern = "GTX\s*10\d\d|TITAN\s+Xp?\b|Tesla\s+P\d|Quadro\s+P\d"
    $driverInfo = & $nvidiaSmi --query-gpu=name,driver_version --format=csv,noheader 2>$null
    $pascalFound = $false
    if ($LASTEXITCODE -eq 0 -and $driverInfo) {
        foreach ($line in @($driverInfo)) {
            $text = ([string]$line).Trim()
            if (-not $text) { continue }
            $parts = $text -split ","
            $gpuName = $parts[0].Trim()
            $driverVersion = ""
            if ($parts.Count -gt 1) {
                $driverVersion = $parts[1].Trim()
            }
            if ($gpuName -notmatch $pascalPattern) { continue }
            $pascalFound = $true
            if ($driverVersion -match "^(\d+)") {
                $driverMajor = [int]$Matches[1]
                if ($driverMajor -lt 570) {
                    Write-Warn "$gpuName uses NVIDIA driver $driverVersion. Ollama requires NVIDIA driver 570+ for GTX 10-series / Pascal GPUs; please update the NVIDIA driver."
                } else {
                    Write-Ok "$gpuName NVIDIA driver $driverVersion (570+ required for Pascal)."
                }
            } else {
                Write-Warn "$gpuName : could not read the NVIDIA driver version (570+ required for Pascal)."
            }
        }
    }
    if ($pascalFound) {
        [Environment]::SetEnvironmentVariable("GGML_CUDA_DISABLE_FUSION", "1", "User")
        $env:GGML_CUDA_DISABLE_FUSION = "1"
        Write-Ok "Pascal / GTX 10-series GPU detected: set GGML_CUDA_DISABLE_FUSION=1 (User) to avoid the Ollama CUDA fusion crash."
        Write-Host "    If Ollama is already running, quit it from the system tray and start it again so it picks up this setting." -ForegroundColor DarkGray
    }
}

# ---------------------------------------------------------------------------
Write-Step "Step 5/8: Ollama and default model"
if (Test-CommandExists "ollama") {
    Write-Ok "Ollama is installed."
} else {
    Write-Warn "Ollama not found."
    Install-WithWinget -Id "Ollama.Ollama" -DisplayName "Ollama" -Note "(OllamaSetup.exe is ~700 MB-1 GB and can take a few minutes; watch your taskbar for any Windows prompt.)"
    if (Test-CommandExists "ollama") {
        Write-Ok "Ollama installed."
    } else {
        Write-Fail "Ollama is still not available. Install it from https://ollama.com/download"
        $Problems += "Ollama"
    }
}

$tags = Get-OllamaTags
if ($null -eq $tags -and (Test-CommandExists "ollama")) {
    Write-Host "    Ollama server is not responding; starting 'ollama serve' in the background..."
    try {
        Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden -ErrorAction Stop | Out-Null
    } catch {
        Write-Warn "Could not start 'ollama serve': $($_.Exception.Message)"
    }
    for ($i = 0; $i -lt 15; $i++) {
        Start-Sleep -Seconds 1
        $tags = Get-OllamaTags
        if ($null -ne $tags) { break }
    }
}

if ($null -eq $tags) {
    Write-Fail "Ollama server is not reachable at $OllamaUrl."
    $Problems += "Ollama server"
} else {
    $modelCount = 0
    if ($tags.models) { $modelCount = @($tags.models).Count }
    if ($modelCount -gt 0) {
        $names = @($tags.models | ForEach-Object { $_.name }) -join ", "
        Write-Ok "Ollama is running with $modelCount model(s): $names"
    } elseif ($SkipModelPull) {
        Write-Warn "Ollama is running, but no models are installed. Skipped model pull (-SkipModelPull)."
    } elseif (Test-CommandExists "ollama") {
        Write-Host "    No models installed. Pulling default model: $DefaultModel"
        Write-Host "    (First download is ~7.5 GB and may take several minutes; live progress appears below.)" -ForegroundColor DarkGray
        $pullProc = Start-Process -FilePath "ollama" -ArgumentList @("pull", $DefaultModel) -NoNewWindow -Wait -PassThru
        if ($pullProc.ExitCode -eq 0) {
            Write-Ok "Pulled $DefaultModel."
        } else {
            Write-Fail "ollama pull $DefaultModel failed (exit code $($pullProc.ExitCode))."
            $Problems += "model pull"
        }
    } else {
        Write-Warn "Ollama is running, but no models are installed and the ollama command was not found."
    }
}

# ---------------------------------------------------------------------------
Write-Step "Step 6/8: ComfyUI and default image checkpoint"
if (-not $ComfyUIPath) {
    if ($env:USERPROFILE) {
        $ComfyUIPath = Join-Path $env:USERPROFILE "ComfyUI_windows_portable"
    } else {
        $ComfyUIPath = Join-Path $RepoRoot "ComfyUI_windows_portable"
    }
} elseif (-not [System.IO.Path]::IsPathRooted($ComfyUIPath)) {
    $ComfyUIPath = Join-Path $RepoRoot $ComfyUIPath
}
$ComfyUIMain = Join-Path $ComfyUIPath "ComfyUI\main.py"
$ComfyArchiveUrl = "https://github.com/Comfy-Org/ComfyUI/releases/download/v0.49.0/ComfyUI_windows_portable_nvidia_cu126.7z"

if ($SkipComfyUI) {
    Write-Warn "Skipped ComfyUI and checkpoint installation (-SkipComfyUI)."
} else {
    if (Test-Path -LiteralPath $ComfyUIMain) {
        Write-Ok "ComfyUI already installed at $ComfyUIPath."
    } else {
        Write-Host "    ComfyUI not found at $ComfyUIPath. Installing ComfyUI v0.49.0 portable (cu126, supports GTX 10-series)."
        Write-Host "    (The download is about 2 GB; live progress appears below. Interrupted downloads resume on the next run.)" -ForegroundColor DarkGray
        $comfyParent = Split-Path -Parent $ComfyUIPath
        $archivePath = Join-Path $comfyParent "ComfyUI_windows_portable_nvidia_cu126.7z"
        if (Save-RemoteFile -Url $ComfyArchiveUrl -Destination $archivePath -DisplayName "ComfyUI portable (cu126)") {
            if (Expand-ComfyArchive -Archive $archivePath -Destination $ComfyUIPath) {
                Write-Ok "ComfyUI installed at $ComfyUIPath."
                # Only delete the archive after extraction succeeded and
                # ComfyUI\main.py is verified to exist.
                if (Test-Path -LiteralPath $ComfyUIMain) {
                    Remove-Item -LiteralPath $archivePath -Force -ErrorAction SilentlyContinue
                }
            } else {
                # Keep the ~2 GB archive so the next run of setup can extract it
                # again without downloading it again.
                Write-Fail "ComfyUI installation failed. The downloaded archive was kept at $archivePath; run setup again to retry without downloading it again."
                $Problems += "ComfyUI"
            }
        } else {
            $Problems += "ComfyUI download"
        }
    }

    if (Test-Path -LiteralPath $ComfyUIMain) {
        $checkpointDir = Join-Path $ComfyUIPath "ComfyUI\models\checkpoints"
        $checkpointPath = Join-Path $checkpointDir $CheckpointFile
        if (Test-Path -LiteralPath $checkpointPath) {
            Write-Ok "Checkpoint already installed: $checkpointPath"
        } else {
            Write-Host "    (The default SDXL checkpoint is about 6.9 GB; live progress appears below. Interrupted downloads resume on the next run.)" -ForegroundColor DarkGray
            if (Save-RemoteFile -Url $CheckpointUrl -Destination $checkpointPath -DisplayName "checkpoint $CheckpointFile") {
                Write-Ok "Checkpoint installed: $checkpointPath"
            } else {
                $Problems += "ComfyUI checkpoint"
            }
        }

        if ($SkipIpAdapter) {
            Write-Warn "Skipped IP-Adapter installation (-SkipIpAdapter)."
        } else {
            $ipNodeDir = Join-Path $ComfyUIPath "ComfyUI\custom_nodes\ComfyUI_IPAdapter_plus"
            if (Test-Path -LiteralPath $ipNodeDir) {
                if ((Test-Path -LiteralPath (Join-Path $ipNodeDir ".git")) -and (Test-CommandExists "git")) {
                    Write-Host "    Updating ComfyUI_IPAdapter_plus..."
                    & git -C $ipNodeDir pull --ff-only | Out-Host
                    if ($LASTEXITCODE -eq 0) {
                        Write-Ok "ComfyUI_IPAdapter_plus updated."
                    } else {
                        Write-Warn "Could not update ComfyUI_IPAdapter_plus (exit code $LASTEXITCODE); keeping existing copy."
                    }
                } else {
                    Write-Ok "ComfyUI_IPAdapter_plus already installed at $ipNodeDir"
                }
            } elseif (Test-CommandExists "git") {
                $customNodesDir = Split-Path -Parent $ipNodeDir
                if (-not (Test-Path -LiteralPath $customNodesDir)) {
                    New-Item -ItemType Directory -Path $customNodesDir -Force | Out-Null
                }
                Write-Host "    Cloning ComfyUI_IPAdapter_plus..."
                & git clone "https://github.com/cubiq/ComfyUI_IPAdapter_plus.git" $ipNodeDir | Out-Host
                if ($LASTEXITCODE -eq 0) {
                    Write-Ok "ComfyUI_IPAdapter_plus installed."
                } else {
                    Write-Fail "Could not clone ComfyUI_IPAdapter_plus (exit code $LASTEXITCODE)."
                    $Problems += "ComfyUI_IPAdapter_plus"
                }
            } else {
                $ipZipUrl = "https://github.com/cubiq/ComfyUI_IPAdapter_plus/archive/refs/heads/main.zip"
                $ipZipPath = Join-Path $ComfyUIPath "ComfyUI_IPAdapter_plus-main.zip"
                if (Save-RemoteFile -Url $ipZipUrl -Destination $ipZipPath -DisplayName "ComfyUI_IPAdapter_plus") {
                    try {
                        $customNodesDir = Split-Path -Parent $ipNodeDir
                        if (-not (Test-Path -LiteralPath $customNodesDir)) {
                            New-Item -ItemType Directory -Path $customNodesDir -Force | Out-Null
                        }
                        Expand-Archive -LiteralPath $ipZipPath -DestinationPath $customNodesDir -Force
                        $extractedNode = Join-Path $customNodesDir "ComfyUI_IPAdapter_plus-main"
                        if ((Test-Path -LiteralPath $extractedNode) -and -not (Test-Path -LiteralPath $ipNodeDir)) {
                            Move-Item -LiteralPath $extractedNode -Destination $ipNodeDir
                        }
                        Remove-Item -LiteralPath $ipZipPath -Force -ErrorAction SilentlyContinue
                        Write-Ok "ComfyUI_IPAdapter_plus installed from zip."
                    } catch {
                        Write-Fail "Could not extract ComfyUI_IPAdapter_plus: $($_.Exception.Message)"
                        $Problems += "ComfyUI_IPAdapter_plus"
                    }
                } else {
                    $Problems += "ComfyUI_IPAdapter_plus"
                }
            }

            $ipAdapterUrl = "https://huggingface.co/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors"
            $ipAdapterPath = Join-Path $ComfyUIPath "ComfyUI\models\ipadapter\ip-adapter-plus_sdxl_vit-h.safetensors"
            if (Save-RemoteFile -Url $ipAdapterUrl -Destination $ipAdapterPath -DisplayName "IP-Adapter Plus SDXL model") {
                Write-Ok "IP-Adapter model ready: $ipAdapterPath"
            } else {
                $Problems += "IP-Adapter model"
            }

            $clipVisionUrl = "https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors"
            $clipVisionPath = Join-Path $ComfyUIPath "ComfyUI\models\clip_vision\CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"
            if (Save-RemoteFile -Url $clipVisionUrl -Destination $clipVisionPath -DisplayName "CLIP-ViT-H-14 vision encoder") {
                Write-Ok "CLIP vision encoder ready: $clipVisionPath"
            } else {
                $Problems += "CLIP vision encoder"
            }

            Write-Host "    Note: IP-Adapter PLUS adds ~1 GB VRAM on top of SDXL (fits 11 GB GTX 1080 Ti at 768x768). Restart ComfyUI after installing or updating." -ForegroundColor DarkGray
        }
        Write-Host "    Note: on GTX 10-series (Pascal) GPUs, do not run update_comfyui_and_python_dependencies.bat; newer PyTorch builds drop GTX 10-series support." -ForegroundColor Yellow
    } else {
        Write-Warn "Skipping the checkpoint download because ComfyUI is not installed at $ComfyUIPath."
    }
}

# ---------------------------------------------------------------------------
Write-Step "Step 7/8: Environment verification and tests"

$checkExit = 1
$testExit = 1
if (Test-Path $VenvPython) {
    & $VenvPython -m app.setup_check | Out-Host
    $checkExit = $LASTEXITCODE
    Write-Host ""
    & $VenvPython -m unittest discover -s tests -v | Out-Host
    $testExit = $LASTEXITCODE
    if ($checkExit -eq 0) { Write-Ok "Environment check passed." } else { Write-Fail "Environment check reported failures." }
    if ($testExit -eq 0) { Write-Ok "Tests passed." } else { Write-Fail "Tests failed." }
} else {
    Write-Fail "Skipping verification because .venv\Scripts\python.exe is missing."
}

# ---------------------------------------------------------------------------
Write-Step "Step 8/8: Next steps"
$lanIp = Get-LanIPv4
Write-Host ""
Write-Host "Start ComfyUI and the server together (Command Prompt or PowerShell):"
Write-Host ""
Write-Host "    cd `"$RepoRoot`""
Write-Host "    .\start.bat"
Write-Host ""
Write-Host "Or start only the server:"
Write-Host ""
Write-Host "    cd `"$RepoRoot`""
Write-Host "    .venv\Scripts\python -m uvicorn app.main:app --host 0.0.0.0 --port 8000"
Write-Host ""
if (-not $SkipComfyUI) {
    Write-Host "ComfyUI folder: $ComfyUIPath"
    Write-Host "Reminder: on GTX 10-series (Pascal) GPUs, do not run update_comfyui_and_python_dependencies.bat."
    Write-Host ""
}
Write-Host "Open on this PC:   http://127.0.0.1:8000"
if ($lanIp) {
    Write-Host "Open on phone:     http://$($lanIp):8000   (phone must be on the same Wi-Fi/LAN)"
} else {
    Write-Host "Open on phone:     http://<PC-LAN-IP>:8000   (run 'ipconfig' to find the IPv4 address)"
}
Write-Host ""

if ($Problems.Count -gt 0 -or $checkExit -ne 0 -or $testExit -ne 0) {
    if ($Problems.Count -gt 0) {
        Write-Fail ("Setup finished with problems: " + ($Problems -join ", "))
    } else {
        Write-Fail "Setup finished, but verification or tests failed (see above)."
    }
    exit 1
}

Write-Ok "Setup complete."
exit 0
