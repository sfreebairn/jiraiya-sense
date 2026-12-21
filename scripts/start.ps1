<#
.SYNOPSIS
    Starts ComfyUI (if it is not already running) and the Jiraiya Sense server.

.DESCRIPTION
    Starts ComfyUI from the portable folder in its own window when nothing is
    listening on port 8188, then runs the Jiraiya Sense server on port 8000 in
    this window. Press Ctrl+C to stop the server. Written for Windows
    PowerShell 5.1.

.EXAMPLE
    .\start.bat
    .\start.bat -SkipComfyUI
    .\start.bat -ComfyUIPath "D:\AI\ComfyUI_windows_portable"
#>
[CmdletBinding()]
param(
    [string]$ComfyUIPath = "",
    [switch]$SkipComfyUI,
    [int]$Port = 8000
)

$ErrorActionPreference = "Continue"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$ComfyUIUrl = "http://127.0.0.1:8188"

function Test-ComfyUIRunning {
    try {
        Invoke-RestMethod -Uri "$ComfyUIUrl/system_stats" -Method Get -TimeoutSec 3 -ErrorAction Stop | Out-Null
        return $true
    } catch {
        return $false
    }
}

function Get-LanIPv4 {
    try {
        $addresses = @(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Stop |
            Where-Object {
                $_.IPAddress -notlike "127.*" -and
                $_.IPAddress -notlike "169.254.*" -and
                $_.PrefixOrigin -ne "WellKnown"
            })
        if ($addresses.Count -gt 0) {
            return $addresses[0].IPAddress
        }
    } catch {
        return $null
    }
    return $null
}

if (-not $ComfyUIPath) {
    if ($env:USERPROFILE) {
        $ComfyUIPath = Join-Path $env:USERPROFILE "ComfyUI_windows_portable"
    } else {
        $ComfyUIPath = Join-Path $RepoRoot "ComfyUI_windows_portable"
    }
} elseif (-not [System.IO.Path]::IsPathRooted($ComfyUIPath)) {
    $ComfyUIPath = Join-Path $RepoRoot $ComfyUIPath
}

Set-Location $RepoRoot
Write-Host "Jiraiya Sense" -ForegroundColor Magenta

if ($SkipComfyUI) {
    Write-Host "Skipping ComfyUI (-SkipComfyUI)." -ForegroundColor Yellow
} elseif (Test-ComfyUIRunning) {
    Write-Host "[ OK ] ComfyUI is already running at $ComfyUIUrl" -ForegroundColor Green
} else {
    $launcher = Join-Path $ComfyUIPath "run_nvidia_gpu.bat"
    if (Test-Path -LiteralPath $launcher) {
        Write-Host "Starting ComfyUI in a new window from $ComfyUIPath ..."
        Start-Process -FilePath $launcher -WorkingDirectory $ComfyUIPath | Out-Null
        $ready = $false
        for ($i = 0; $i -lt 90; $i++) {
            Start-Sleep -Seconds 1
            if (Test-ComfyUIRunning) {
                $ready = $true
                break
            }
        }
        if ($ready) {
            Write-Host "[ OK ] ComfyUI is running at $ComfyUIUrl" -ForegroundColor Green
        } else {
            Write-Host "[WARN] ComfyUI did not answer at $ComfyUIUrl within 90 seconds. Check the ComfyUI window; the server will start anyway." -ForegroundColor Yellow
        }
    } else {
        Write-Host "[WARN] ComfyUI was not found at $ComfyUIPath. Run .\setup.bat to install it. The server will start anyway, but photos will not work until ComfyUI runs." -ForegroundColor Yellow
    }
}

if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Host "[FAIL] $VenvPython is missing. Run .\setup.bat first." -ForegroundColor Red
    exit 1
}

$lanIp = Get-LanIPv4
Write-Host ""
Write-Host "Open on this PC:   http://127.0.0.1:$Port"
if ($lanIp) {
    Write-Host "Open on phone:     http://$($lanIp):$Port"
} else {
    Write-Host "Open on phone:     http://<PC-LAN-IP>:$Port   (run 'ipconfig' to find the IPv4 address)"
}
Write-Host "Press Ctrl+C to stop the server."
Write-Host ""

& $VenvPython -m uvicorn app.main:app --host 0.0.0.0 --port $Port
exit $LASTEXITCODE
