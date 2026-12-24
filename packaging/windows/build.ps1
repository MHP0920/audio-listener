# Build the Windows portable folder (PyInstaller) and optional Inno installer.
# Windows behaviour is NOT_LIVE_VERIFIED; no driver is bundled.
param(
    [switch]$WithModels,
    [string]$Model = "small",
    [switch]$Installer
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
$Build = Join-Path $Root "packaging\build"
New-Item -ItemType Directory -Force -Path $Build | Out-Null

# "py -3" picks the newest Python installed, which may have no wheels for the
# dependencies yet. Use the "python" on PATH, the launcher only without one.
$HasPython = $false
if (Get-Command python -ErrorAction SilentlyContinue) {
    try { & python -c "import sys" *> $null; $HasPython = ($LASTEXITCODE -eq 0) } catch { }
}
function Invoke-Python { if ($HasPython) { & python @args } else { & py -3 @args } }
# PowerShell does not stop on a failing native command: check every one.
function Assert-LastExit($What) { if ($LASTEXITCODE -ne 0) { throw "$What failed with exit code $LASTEXITCODE" } }

Invoke-Python -c "import sys; print('Building with Python', sys.version)"
Invoke-Python -m pip install --upgrade pip
Invoke-Python -m pip install -r requirements.txt pyinstaller
Assert-LastExit "pip install"

if ($WithModels) {
    $ModelDir = Join-Path $Build "models"
    New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
    $env:AUDIO_WHISPER_MODELS = $ModelDir
    Invoke-Python -m audio_whisper.models install $Model
    Assert-LastExit "model install"
}

Push-Location (Join-Path $PSScriptRoot "")
Invoke-Python -m PyInstaller --noconfirm --clean --distpath (Join-Path $Build "pyinstaller\dist") --workpath (Join-Path $Build "pyinstaller\work") audio-whisper.spec
Assert-LastExit "pyinstaller"
Pop-Location

if ($WithModels) {
    $Portable = Join-Path $Build "pyinstaller\dist\audio-whisper"
    Copy-Item -Recurse -Force (Join-Path $Build "models") (Join-Path $Portable "models")
}

if ($Installer) {
    $Iscc = Get-Command iscc.exe -ErrorAction SilentlyContinue
    if (-not $Iscc) { throw "Inno Setup (iscc.exe) is not installed" }
    & $Iscc.Source (Join-Path $PSScriptRoot "audio-whisper.iss")
}
Write-Host "Windows build complete. Windows behaviour is NOT_LIVE_VERIFIED."
