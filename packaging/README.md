# Packaging audio-whisper v2

The wheel/sdist stays small: **model weights are not inside the Python wheel**.
Offline readiness comes from one of these explicit options:

1. a distribution bundle (`.deb`/AppImage/Windows installer) built with
   `--with-models` / `-WithModels`;
2. `audio-whisper-models install NAME` into the user model directory; or
3. copying a CTranslate2 model directory into a bundled/user location and
   selecting it in Settings.

`audio_whisper.models` searches `AUDIO_WHISPER_MODELS`,
`AUDIO_WHISPER_BUNDLED_MODELS`, `audio_whisper/models_bundled`,
`/usr/share/audio-whisper/models`, the executable directory (`models`) and the
per-user data directory. Listening never downloads from Hugging Face.

**Windows status: `NOT_LIVE_VERIFIED`.** The PyInstaller/Inno Setup recipes are
delivered and exercised on `windows-latest` CI, but this project's only
reference VM is Linux. No real GTX 1650 Ti/CUDA, Windows audio routing or
Windows GUI run was measured. Do not claim Windows verified until that is done.

## Python wheel and sdist

```bash
python3 -m pip install build
python3 -m build                 # dist/audio_whisper-2.0.0-py3-none-any.whl + tar.gz
python3 -m pip install dist/audio_whisper-2.0.0-py3-none-any.whl
audio-whisper                    # GUI entry point
audio-whisper-models list        # model registry
```

Optional extras:

```bash
python3 -m pip install 'audio-whisper[models]'    # huggingface_hub + tqdm installer
python3 -m pip install 'audio-whisper[keyring]'   # OS keyring for Groq keys
```

The wheel contains `audio_whisper/assets/bell.wav` and all v2 modules; CI checks
that no `model.bin` is present.

## Debian/Ubuntu (.deb)

```bash
sudo apt install dpkg-dev fakeroot python3-venv
python3 -m pip install build
./packaging/linux/build_deb.sh                 # no weights (~small)
./packaging/linux/build_deb.sh --with-models   # bundles the 'small' model
AUDIO_WHISPER_BUNDLE_MODELS=large-v3-turbo,small \
  ./packaging/linux/build_deb.sh --with-models
```

The script creates a private venv under `/opt/audio-whisper`, a launcher in
`/usr/bin/audio-whisper`, the desktop file, and (with `--with-models`) weights
in `/usr/share/audio-whisper/models` plus `LICENSES.txt`. Build-time network is
used only by this explicit packaging step.

Model licences: Whisper weights are MIT; the common CTranslate2 conversions are
MIT. Always confirm the model card of a third-party conversion before
redistributing. PhoWhisper originals are BSD-3-Clause but are Transformers
checkpoints: convert them to CTranslate2 before bundling (`ct2-transformers-
converter`) and keep the upstream licence notice.

## AppImage

```bash
AUDIO_WHISPER_BUNDLE_MODELS=small ./packaging/linux/build_appimage.sh
```

Produces `packaging/build/AudioWhisper.AppDir` (and an `.AppImage` when
`appimagetool` is installed). `AppRun` sets `AUDIO_WHISPER_BUNDLED_MODELS` to
the bundled directory.

## Windows (PyInstaller + Inno Setup) — NOT_LIVE_VERIFIED

From `packaging/windows` in PowerShell:

```powershell
.\build.ps1                         # portable folder only
.\build.ps1 -WithModels             # also fetch the 'small' CT2 model
.\build.ps1 -WithModels -Installer  # also build the Inno Setup installer
```

Outputs:

- `packaging/build/pyinstaller/dist/audio-whisper/` (portable folder);
- `packaging/build/models/` when models are bundled;
- `packaging/build/installer/audio-whisper-2.0.0-setup.exe` when Inno Setup
  (`iscc.exe`) is installed.

`audio-whisper.spec` collects `ctranslate2`/`onnxruntime` DLLs and the bell
asset. `audio-whisper.iss` installs to `{autopf}\audio-whisper`, optionally
adding the model bundle to `{app}\models`. The app finds that directory via its
executable-relative bundled-model search.

Notes:

- No virtual audio driver is shipped. VB-CABLE is donationware; the app only
  detects it and links to the official site (`https://vb-audio.com/Cable/`).
- Code signing is not configured; sign the portable folder and installer with
  your own certificate before distributing.
- Build/package the app on Windows itself: PyInstaller is not a cross-compiler.

## CI

`.github/workflows/ci.yml` runs:

- Linux: offscreen pytest suite, `benchmark.py --help`, sdist/wheel build and a
  wheel-content check;
- Linux `.deb` recipe;
- Windows: offscreen pytest (mocked APIs, no keys), PyInstaller build and an
  artifact explicitly named `NOT_LIVE_VERIFIED`.

CI sets `HF_HUB_OFFLINE=1`: no model is downloaded during tests.

## Release checklist

1. `QT_QPA_PLATFORM=offscreen python3 -m pytest -q`
2. `python3 scripts/benchmark.py --help`
3. `python3 -m build` and inspect the wheel (no weights).
4. Build the `.deb`/installer; verify `audio-whisper-models verify NAME`.
5. On a real Windows + GTX 1650 Ti machine, record RTF and WER before changing
   the `NOT_LIVE_VERIFIED` label.
