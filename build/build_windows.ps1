<#
.SYNOPSIS
    Build single-file NeuroViewDICOM.exe (zero dependencies) and Python wheel into release/.
.PARAMETER WheelOnly
    Only build Python wheel/sdist packages (skip PyInstaller single-file executable).
#>
param(
    [switch]$WheelOnly
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
$WorkDir = Join-Path $PSScriptRoot "work"
$ReleaseDir = Join-Path $RootDir "release"

New-Item -ItemType Directory -Force -Path $WorkDir, $ReleaseDir | Out-Null
Push-Location $RootDir

try {
    Write-Host "[1/3] Ensuring build dependencies are installed..." -ForegroundColor Cyan
    python -m pip install --upgrade pip build | Out-Null

    Write-Host "[2/3] Building Python wheel & sdist into release/..." -ForegroundColor Cyan
    python -m build --outdir "$ReleaseDir"

    if (-not $WheelOnly) {
        Write-Host "[3/3] Building single-file NeuroViewDICOM.exe via PyInstaller into release/..." -ForegroundColor Cyan
        python -m pip install pyinstaller | Out-Null
        pyinstaller --noconfirm `
            --workpath "$WorkDir" `
            --distpath "$ReleaseDir" `
            (Join-Path $PSScriptRoot "neuroview.spec")
        Write-Host "Standalone single-file executable ready at: $ReleaseDir\NeuroViewDICOM.exe" -ForegroundColor Green
    } else {
        Write-Host "[3/3] Skipped PyInstaller (-WheelOnly)." -ForegroundColor Yellow
    }

    Write-Host "Build completed successfully. Artifacts are in: $ReleaseDir" -ForegroundColor Green
} finally {
    Pop-Location
}
