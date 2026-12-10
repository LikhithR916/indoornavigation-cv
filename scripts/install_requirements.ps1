# Install all required and optional dependencies into .venv inside this repository folder.
# Usage (PowerShell in repository root):
#   powershell -ExecutionPolicy Bypass -File .\scripts\install_requirements.ps1
param(
    [switch]$IncludeVision = $true,
    [switch]$IncludeLive = $true,
    [switch]$IncludeDev = $true
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
        Write-Host "Creating Python 3.11 virtual environment in .venv..."
        py -3.11 -m venv .venv
    }

    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

    if ($IncludeVision) {
        .\.venv\Scripts\python.exe -m pip install -r requirements-vision.txt
    }
    if ($IncludeLive) {
        .\.venv\Scripts\python.exe -m pip install -r requirements-live.txt
    }
    if ($IncludeDev) {
        .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
    }

    Write-Host "All requested requirements installed into $RepoRoot\.venv"
}
finally {
    Pop-Location
}
