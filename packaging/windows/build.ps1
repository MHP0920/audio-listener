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

py -3 -m pip install --upgrade pip
py -3 -m pip install -r requirements.txt pyinstaller

if ($WithModels) {
    $ModelDir = Join-Path $Build "models"
    New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
    $env:AUDIO_WHISPER_MODELS = $ModelDir
    py -3 -m audio_whisper.models install $Model
}

Push-Location (Join-Path $PSScriptRoot "")
pyinstaller --noconfirm --clean --distpath (Join-Path $Build "pyinstaller\dist") --workpath (Join-Path $Build "pyinstaller\work") audio-whisper.spec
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
