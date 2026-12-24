# Build the Windows standalone folder with PyInstaller (NOT_LIVE_VERIFIED).
# Optional switches:
#   -Gpu      install requirements-gpu.txt and bundle NVIDIA DLLs into app root
#   -Console  build with console=True (useful for diagnostics/smoke-test logs)
#   -OneFile  build a single self-extracting exe (slower start) instead of a folder
param(
    [switch]$Gpu,
    [switch]$Console,
    [switch]$OneFile
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$BuildDir = if ($env:STANDALONE_BUILD_DIR) { $env:STANDALONE_BUILD_DIR } else { Join-Path $Root "packaging\build\standalone-windows" }
$UseGpu = $Gpu -or ($env:AUDIO_WHISPER_GPU -match '^(1|true|yes|on)$')
$UseConsole = $Console -or ($env:AUDIO_WHISPER_CONSOLE -match '^(1|true|yes|on)$')
if ($UseGpu) { $env:AUDIO_WHISPER_GPU = "1" } else { $env:AUDIO_WHISPER_GPU = "" }
if ($UseConsole) { $env:AUDIO_WHISPER_CONSOLE = "1" } else { $env:AUDIO_WHISPER_CONSOLE = "" }
if ($OneFile) { $env:AUDIO_WHISPER_ONEFILE = "1" } else { $env:AUDIO_WHISPER_ONEFILE = "" }
# PowerShell 5 does not stop on a failing native command: check every one.
function Assert-LastExit($What) { if ($LASTEXITCODE -ne 0) { throw "$What failed with exit code $LASTEXITCODE" } }
Set-Location $Root
# "py -3" picks the newest Python installed, which may have no wheels for the
# dependencies yet (CI runners ship 3.15 next to the one setup-python selects).
# Use the "python" on PATH, and the launcher only when there is no working one.
$HasPython = $false
if (Get-Command python -ErrorAction SilentlyContinue) {
    try { & python -c "import sys" *> $null; $HasPython = ($LASTEXITCODE -eq 0) } catch { }
}
if ($HasPython) { & python -m venv (Join-Path $BuildDir "venv") }
else { & py -3 -m venv (Join-Path $BuildDir "venv") }
Assert-LastExit "venv creation"
$Python = Join-Path $BuildDir "venv\Scripts\python.exe"
& $Python -c "import sys; print('Building with Python', sys.version)"
& $Python -m pip install --upgrade pip
if ($UseGpu) {
    & $Python -m pip install -r requirements.txt pyinstaller -r requirements-gpu.txt
} else {
    & $Python -m pip install -r requirements.txt pyinstaller
}
Assert-LastExit "pip install"
& (Join-Path $BuildDir "venv\Scripts\pyinstaller.exe") --noconfirm --clean `
  --distpath (Join-Path $BuildDir "dist") --workpath (Join-Path $BuildDir "work") `
  (Join-Path $PSScriptRoot "audio-whisper.spec")
Assert-LastExit "pyinstaller"
$BinName = if ($OneFile) { "dist\audio-whisper.exe" } else { "dist\audio-whisper-standalone\audio-whisper.exe" }
$Bin = Join-Path $BuildDir $BinName
if (-not (Test-Path $Bin)) { throw "standalone binary missing: $Bin" }
$SmokeLog = Join-Path $BuildDir "smoke-test.log"
if (Test-Path $SmokeLog) { Remove-Item $SmokeLog -Force }
$env:AUDIO_WHISPER_SMOKE_LOG = $SmokeLog
$Smoke = Start-Process -FilePath $Bin -ArgumentList '--smoke-test' -Wait -PassThru
if ($Smoke.ExitCode -ne 0) {
    if (Test-Path $SmokeLog) { Get-Content $SmokeLog | Write-Host }
    throw "smoke-test failed with exit code $($Smoke.ExitCode); log: $SmokeLog"
}
if (-not (Test-Path $SmokeLog)) { throw "smoke-test log missing: $SmokeLog" }
if (Get-ChildItem (Join-Path $BuildDir "dist") -Recurse -Filter model.bin) { throw "model.bin must not be bundled" }
Write-Host "Windows standalone recipe built (NOT_LIVE_VERIFIED): $Bin (GPU=$UseGpu Console=$UseConsole OneFile=$OneFile; smoke log: $SmokeLog)"
