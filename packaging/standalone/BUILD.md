# audio-whisper standalone builds (Windows / Linux)

This directory holds the standalone packaging recipe for Mission E:

| File | Purpose |
|---|---|
| `entry.py` | Launcher used by the standalone binary; `--smoke-test` verifies bundled imports with offscreen Qt, writes a log file and exits 0/1 |
| `audio-whisper.spec` | PyInstaller onedir recipe (collects Qt/ctranslate2/onnxruntime/faster-whisper binaries, bell asset, shared hidden imports, optional GPU DLLs, no models) |
| `../hidden_imports.py` | Single shared hidden-imports list loaded by both standalone and windows specs |
| `build_linux.sh` | Builds a Linux standalone folder in a scratch venv and smoke-tests it |
| `build_windows.ps1` | Builds a Windows standalone folder with optional `-Gpu` / `-Console` switches (recipe only here; Windows is `NOT_LIVE_VERIFIED`) |
| `.github/workflows/standalone.yml` | CI: Linux built + smoke-tested, Windows built on `windows-latest` and labelled `NOT_LIVE_VERIFIED` |

## PyInstaller (primary recipe)

From the repository root (`audio-whisper`), in `cmd.exe`:

```bat
REM CPU-only standalone build (default)
set STANDALONE_BUILD_DIR=%TEMP%\standalone-windows
powershell -ExecutionPolicy Bypass -File packaging\standalone\build_windows.ps1

REM Console build (shows stdout/stderr; useful for diagnostics)
powershell -ExecutionPolicy Bypass -File packaging\standalone\build_windows.ps1 -Console

REM GPU-enabled standalone build: installs requirements-gpu.txt and bundles
REM cublas64_12 / cudnn / cuda_nvrtc DLLs next to audio-whisper.exe
set AUDIO_WHISPER_GPU=1
powershell -ExecutionPolicy Bypass -File packaging\standalone\build_windows.ps1 -Gpu -Console
```

The equivalent environment-only form works too:
`set AUDIO_WHISPER_GPU=1` and `set AUDIO_WHISPER_CONSOLE=1` before invoking the
PowerShell script without switches. The GPU install adds the NVIDIA wheels from
`requirements-gpu.txt` (~1.3 GB); the spec then calls
`collect_dynamic_libs('nvidia.cublas'|'nvidia.cudnn'|'nvidia.cuda_nvrtc', destdir='.')`
and `gpu_setup.discover_nvidia_libs` searches the executable directory,
`_internal` and `sys._MEIPASS` when frozen. Real GPU loading on Windows remains
`NOT_LIVE_VERIFIED`.

The script creates a clean venv (or reuses `STANDALONE_PYTHON` for an existing
environment), installs `requirements.txt` plus `pyinstaller` (and
`requirements-gpu.txt` with `-Gpu`), builds with
`packaging/standalone/audio-whisper.spec` into
`dist/audio-whisper-standalone/`, runs the smoke test via
`Start-Process -FilePath <exe> -ArgumentList '--smoke-test' -Wait -PassThru`
and fails when `ExitCode -ne 0` (the log path is
`%STANDALONE_BUILD_DIR%\smoke-test.log`), asserts that no `model.bin` is
present, and prints the folder size.

Linux build from the repository root:

```bash
STANDALONE_BUILD_DIR="$AGENTOS_SCRATCH/standalone-linux" \
  bash packaging/standalone/build_linux.sh
```

### Nuitka alternative

PyInstaller is the tested recipe; Nuitka is an optional alternative:

```bash
python -m pip install nuitka
python -m nuitka --standalone --assume-yes-for-downloads \
  --enable-plugin=pyqt6 --include-data-dir=audio_whisper/assets=audio_whisper/assets \
  --output-dir=packaging/build/nuitka packaging/standalone/entry.py
```

Nuitka requires a working C compiler and is not used by CI. It must not bundle
model weights either.

## Smoke test and its log

`audio-whisper.exe --smoke-test` writes a log file and prints its path. On a
windowed build (without `-Console`) the log is the reliable record:

```bat
set AUDIO_WHISPER_SMOKE_LOG=%TEMP%\audio-whisper-smoke.log
start /wait "" "%TEMP%\standalone-windows\dist\audio-whisper-standalone\audio-whisper.exe" --smoke-test
echo ExitCode=%ERRORLEVEL%
type "%AUDIO_WHISPER_SMOKE_LOG%"
```

Expected: `ExitCode=0` and the log contains
`audio-whisper smoke-test OK version=2.0.0`. A failure exits non-zero and the
log contains the traceback.

## Sizes and model-bundling policy

- **Model weights are never bundled in the standalone folder or wheel.**
  No `model.bin` may appear under `dist/` (the build script and CI both assert
  this). Users install/choose models separately via `audio-whisper-models` or
  the in-app downloader, and model directories are searched at runtime.
- Reference Linux guest build (VM `vm_5096d0d6eeef`, PyInstaller 6.22.3,
  Python 3.13.5, cached environment with Qt/ctranslate2/onnxruntime): **542 MB**
  model-free folder. Size varies by OS, Python and wheel versions; the measured
  figure is recorded in `docs/REPORT_v6.md` under "Standalone build".
- License policy: Whisper weights are MIT; the common CTranslate2 conversions
  are MIT; PhoWhisper originals are BSD-3-Clause; PhoASR is
  BSD-3-Clause-Clear plus the Qualcomm Responsible AI License (research /
  educational; review before redistributing); VIVOS is CC BY-NC-SA 4.0 and is
  never bundled. When a licence is unclear/NC, do not bundle: offer in-app
  download only. Never fabricate a licence field.
- **No unsigned kernel drivers are installed.** Virtual audio cards use
  PulseAudio/PipeWire null sinks (Linux) or detect existing VB-CABLE/VoiceMeeter
  (Windows); the app never installs a kernel driver.

## CI workflow

`.github/workflows/standalone.yml`:
- `ubuntu-latest`: headless libraries, `build_linux.sh`, size print, no-model
  assertion, upload `audio-whisper-linux-standalone`.
- `windows-latest`: `build_windows.ps1`, upload artifact explicitly named
  `audio-whisper-windows-standalone-NOT_LIVE_VERIFIED`.

## Verification status

- **Windows**: build recipe/CI only; **NOT_LIVE_VERIFIED** on real Windows
  hardware, WASAPI loopback, GPU/CUDA or Zoom.
- **Linux (MEASURED on the guest)**: the PyInstaller folder was built in
  `$AGENTOS_SCRATCH/standalone-linux`, smoke-tested with
  `QT_QPA_PLATFORM=offscreen dist/audio-whisper-standalone/audio-whisper --smoke-test`
  -> `audio-whisper smoke-test OK version=2.0.0`, no `model.bin` found, folder
  size **542 MB**. Optional XCB system library warnings noted (offscreen test
  unaffected).
- GPU/CUDA, Zoom loopback, Discord webhooks and third-party STT providers stay
  `NOT_LIVE_VERIFIED` in all cases.
