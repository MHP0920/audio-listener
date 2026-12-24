# Windows 11 manual checklist — audio-whisper PyInstaller build (NOT_LIVE_VERIFIED)

All steps below are **NOT_LIVE_VERIFIED** on the Linux verification guest.  Run them
yourself on Windows 11 (GTX 1650 Ti) from an elevated or normal `cmd.exe`; they are the
manual acceptance for the Windows/GPU-only behaviour that Linux tests cannot execute.
Use a scratch build folder, never commit generated build outputs or model weights.

## 1. Build the standalone `.exe` (CPU and optional GPU)

```bat
cd C:\path\to\audio-whisper
set STANDALONE_BUILD_DIR=%TEMP%\standalone-windows
powershell -ExecutionPolicy Bypass -File packaging\standalone\build_windows.ps1
```

Expected: exit code 0; `%TEMP%\standalone-windows\dist\audio-whisper-standalone\audio-whisper.exe`
exists; no `model.bin` under `dist`; script prints
`Windows standalone recipe built (NOT_LIVE_VERIFIED)`.

Optional console build (visible stdout/stderr):

```bat
powershell -ExecutionPolicy Bypass -File packaging\standalone\build_windows.ps1 -Console
```

Optional GPU build (installs `requirements-gpu.txt`, ~1.3 GB, and bundles
`cublas64_12*.dll` / `cudnn*.dll` / cuda_nvrtc DLLs next to the exe):

```bat
set AUDIO_WHISPER_GPU=1
powershell -ExecutionPolicy Bypass -File packaging\standalone\build_windows.ps1 -Gpu -Console
```

Expected for GPU build: pip installs `requirements-gpu.txt`; the build exits 0 with the
same `NOT_LIVE_VERIFIED` banner; `audio-whisper.exe` directory contains
`cublas64_12.dll` and `cudnn*.dll` (and any `cuda_nvrtc` DLLs).  If only `AUDIO_WHISPER_GPU=1`
is set, the environment-only path is equivalent.

## 2. Smoke test (`--smoke-test` exit code and log)

```bat
set AUDIO_WHISPER_SMOKE_LOG=%TEMP%\audio-whisper-smoke.log
set QT_QPA_PLATFORM=offscreen
start /wait "" "%TEMP%\standalone-windows\dist\audio-whisper-standalone\audio-whisper.exe" --smoke-test
echo ExitCode=%ERRORLEVEL%
type "%AUDIO_WHISPER_SMOKE_LOG%"
```

Expected: `ExitCode=0`; the log contains
`audio-whisper smoke-test OK version=2.0.0`; stdout (or the printed path) identifies the
log file.  The build script performs the same check with
`Start-Process -FilePath $Bin -ArgumentList '--smoke-test' -Wait -PassThru` and fails if
`ExitCode -ne 0`; its log is `%STANDALONE_BUILD_DIR%\smoke-test.log`.

Failure-path check (expected: non-zero exit and traceback in the log): build with a
broken install or temporarily move `audio_whisper\matcher.py` aside before building;
`ExitCode` must be non-zero and the log must contain the traceback.  Restore the file
before continuing.

## 3. Start the app window

```bat
start "" "%TEMP%\standalone-windows\dist\audio-whisper-standalone\audio-whisper.exe"
```

Expected: the `audio-whisper` GUI opens without a console window, no Qt/plugin import
error, no missing-DLL dialog.  Check Settings → `Check GPU…` shows the GTX 1650 Ti,
compute capability, VRAM and driver; compute type Auto selects an allowed type
(`int8_float16` on Turing when reported).

## 4. GPU / CUDA load (GTX 1650 Ti) — NOT_LIVE_VERIFIED

1. Install a local model via Settings → `Install model (offline)` (or use a preinstalled
   CT2 path); no model weights are bundled.
2. Select `GPU / CUDA (auto)` (or compute type `int8_float16` / `int8_float32`) and
   click `Start listening`.
3. Watch the status bar / transcript / optional `-Console` window.

Expected (GPU-enabled build with `requirements-gpu.txt`): model loads on CUDA without
the repeating error `Library cublas64_12.dll is not found or cannot be loaded`.
Expected (if DLLs/runtime are absent): one clear error naming the searched directories
and remedies (`pip install -r requirements-gpu.txt`, `AUDIO_WHISPER_GPU=1` /
`build_windows.ps1 -Gpu`, or switch to CPU); the app offers to switch to CPU / int8
once, Stop works, and the same error is not repeated for every audio chunk.  After
accepting the switch, `Compute device` shows CPU and `Compute type` shows `int8`.

## 5. Denoise lock (DeepFilterNet is optional and not bundled)

```bat
set AUDIO_WHISPER_CONFIG=%TEMP%\audio-whisper-config.json
type nul > "%AUDIO_WHISPER_CONFIG%"
echo {"denoise": true}> "%AUDIO_WHISPER_CONFIG%"
start "" "%TEMP%\standalone-windows\dist\audio-whisper-standalone\audio-whisper.exe"
```

Without installing `df`/DeepFilterNet (the default standalone build):
Expected: the Settings → Streaming & denoise checkbox is disabled/greyed, its tooltip
and status label explain `pip install deepfilternet` (optional; pulls torch; not
bundled); because the saved config requested `denoise: true`, it is turned OFF
automatically and reported once in the status bar (the label explains the missing
library).  No repeated `DeepFilterNet is not installed` chunk errors appear while
listening, and transcription still runs on the unmodified audio.  If you separately
install `pip install deepfilternet` and restart the app, the checkbox becomes enabled
and can be toggled ON; actual denoising quality/efficiency remains NOT_LIVE_VERIFIED.

## 6. Stop works after a chunk error

1. Start listening with a valid model/keyword (local or API mode).
2. Trigger a transient chunk error (for example, in API mode temporarily point the
   OpenAI-compatible endpoint at an unreachable port, or disrupt the network/device
   for one chunk) and observe several chunks fail.
   Expected: UI stays listening; status bar shows the error message; transcript gets
   `[ERROR] Chunk ... failed: ...` lines; **no modal dialog per chunk**; Stop remains
   enabled.
3. Click `Stop listening`.
   Expected: the worker stops promptly, Stop disables, Start re-enables, status shows
   `Stopped`, and no late/stale state signal re-enables Stop or starts a second session.
4. Start again while a worker is still running; expected: no second session starts,
   Start stays disabled while the old worker runs.

Permanent error check (for example start with the model removed or GPU DLLs missing):
Expected: the worker stops itself, the error is reported **once** (one dialog + one
`[ERROR]` transcript line), the UI returns to IDLE, Start stays disabled until the old
worker has actually finished, and then Start is enabled.  Stop is not needed to keep
the worker from looping over chunks.

## 7. Known limits

- Windows/GPU/WASAPI checks above are **NOT_LIVE_VERIFIED** until you run them on your
  Windows 11 + GTX 1650 Ti machine; Linux automated tests only cover offscreen GUI
  fakes, spec/ps1 text, fake frozen directories and blocked-import denoise guards.
- Model weights are never bundled; no unsigned kernel driver is installed.
