# audio-whisper v3

A local-first desktop app that listens to **system audio loopback** (or a
virtual sound card), transcribes it with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), and alerts you when
fuzzy-matched keywords appear. Vietnamese is the default language. v2 adds
offline model bundling, honest download/loading progress, per-device tuning,
Groq and OpenAI-compatible API engines, and a Linux/Windows virtual sound card.

![audio-whisper v2 main window](docs/screenshots/main_v2.png)

Everything can run locally; API mode is optional and sends audio only to the
endpoint you configure.

## What is new in v2

- **Offline-ready models.** The wheel stays small. Weights can be bundled by the
  `.deb`/AppImage/Windows installer, installed into a local model directory, or
  selected from a bundled directory. **Listening never downloads silently.**
- **Honest progress.** The GUI shows `Downloading model <name>` with a byte
  progress bar and Cancel, then `Loading model <name>`, then opens the device.
  `Listening...` appears only after the model is loaded **and** the audio device
  is open **and** a real chunk has arrived. Errors are shown and return the UI
  to idle.
- **Faster, more accurate streaming (local).** Per-device model/compute
  defaults, VAD utterance cutting with a short boundary overlap,
  `condition_on_previous_text=False`, beam tuning, keyword `initial_prompt`,
  fixed `language=vi`, hallucination filtering, bounded backpressure and a
  real-time-factor (RTF) indicator.
- **Two engine modes** in Settings: Local (faster-whisper) and API.
  - Groq: one or many keys, least-used rotation, automatic 429/Retry-After
    cooldown, auth-failure skip, usage/cooldown per key, live model list with a
    static fallback.
  - Generic OpenAI-compatible endpoint: base URL + key + model via
    `/v1/audio/transcriptions`.
  - Keys use the OS keyring when available, otherwise a user-only 0600 file;
    they are masked and never logged.
- **Virtual sound card.** Linux creates a PulseAudio/PipeWire null sink
  (`AudioWhisper_Virtual`) with a monitor source; silent capture is the default,
  with an optional monitor passthrough toggle (off by default). Windows detects
  VB-CABLE/VoiceMeeter and gives legitimate setup guidance (no bundled driver).
- **Benchmark + packaging.** `scripts/benchmark.py` reports RTF per model and
  WER/CER only when references are supplied. Linux `.deb`/AppImage and Windows
  PyInstaller/Inno Setup recipes plus CI are included.

## Features kept from v1/v1.1

- Loopback capture: PulseAudio/PipeWire monitor sources on Linux, WASAPI
  loopback on Windows; microphone off by default with an optional toggle.
- Selectable faster-whisper model and CPU/int8 or CUDA compute.
- Fuzzy keyword matching: accent/case-insensitive (including Vietnamese
  `đ → d`), multiple keywords, adjustable threshold (80% default).
- Desktop notification plus the bundled `bell.wav`, at most **3 rings per
  event**, with an immediate Stop/Mute button.
- Statistics charts (overall/per-session frequency and similarity) and CSV
  export with `timestamp,keyword,similarity,text,session`. Charts use the
  optional `matplotlib` extra; without it the tab shows an install hint and the
  rest of the app still works (`pip install 'audio-whisper[charts]'`).
- Backend selection is strictly by `sys.platform`; a stale saved device id
  falls back to the system default with a warning.

## Requirements

- Python 3.10–3.13, 64-bit (PyQt6, ctranslate2 and onnxruntime need wheels).
- Linux (PulseAudio or PipeWire) or Windows 10/11.
- Optional NVIDIA GPU with a current driver and CUDA 12/cuDNN 9 runtime for
  GPU mode. CPU mode needs no GPU.

## Install — Linux

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip \
    pulseaudio-utils libportaudio2 libpulse0 \
    libegl1 libxkbcommon-x11-0 libgl1 libdbus-1-3 libfontconfig1

python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[models,keyring]"    # or: pip install -r requirements.txt
```

`pulseaudio-utils` provides `pactl` (virtual card) and `parec` (capture).
On a PipeWire desktop the PulseAudio compatibility service is normally active.

## Install — Windows

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -3 -m pip install --upgrade pip
py -3 -m pip install -e ".[models,keyring]"
```

`soundcard` (WASAPI loopback) and `PyAudioWPatch` are installed by the Windows
environment markers. If PowerShell blocks activation, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## Offline models (bundled or installed)

Model directories are searched in this order:

1. an explicit local path typed/selected in the GUI;
2. `AUDIO_WHISPER_BUNDLED_MODELS` (one or more paths separated by `os.pathsep`);
3. `audio_whisper/models_bundled/` next to the package;
4. `/usr/share/audio-whisper/models` and `/usr/local/share/audio-whisper/models`
   on Linux, or the executable's `models/` directory on Windows;
5. `AUDIO_WHISPER_MODELS`, else the per-user data directory:
   - Linux: `~/.local/share/audio-whisper/models`
   - Windows: `%LOCALAPPDATA%\audio-whisper\models`

A directory is accepted when it contains a CTranslate2 `model.bin` (plus
`config.json`/tokenizer files). The install directory name is the short model
name, e.g. `small`, `large-v3-turbo`.

### Installer command

```bash
python3 -m audio_whisper.models list          # known models + licences
python3 -m audio_whisper.models recommend     # model/compute for THIS machine
python3 -m audio_whisper.models install small # explicit download
python3 -m audio_whisper.models verify small
python3 -m audio_whisper.models where         # all search directories
```

The GUI has the same flow under **Settings → Install model (offline)** with a
byte progress bar and Cancel. The first Start with a missing model refuses to
begin and tells you to install; it will not contact Hugging Face while
"listening".

### Distribution bundles

```bash
./packaging/linux/build_deb.sh --with-models
AUDIO_WHISPER_BUNDLE_MODELS=large-v3-turbo ./packaging/linux/build_appimage.sh
```

A small wheel does not contain weights. The `.deb` installs bundles into
`/usr/share/audio-whisper/models`; the AppImage sets
`AUDIO_WHISPER_BUNDLED_MODELS`. See [packaging/README.md](packaging/README.md)
for licence notes.

## Run

```bash
audio-whisper                 # installed entry point
# or
python3 -m audio_whisper.app
```

Typical workflow:

1. Enter keywords, e.g. `xin chào, khẩn cấp, đường phố`.
2. Keep the device on **System default loopback** (microphone off).
3. Leave **Auto-select model && compute** on, or pick a model/compute yourself.
4. Keep language `vi` (or change it).
5. Press **Start listening**. You will see `Loading model <name>`, then the
   device opens, and only then `Listening...`.
6. Matches appear in the table and trigger the notification/bell. The RTF label
   shows how fast the machine is keeping up.

## Honest GUI states

`audio_whisper/state.py` is a Qt-free state machine:

```
IDLE -> DOWNLOADING (bytes/percent, cancel) -> LOADING -> OPENING_DEVICE
     -> LISTENING (only after the first chunk)
any error -> ERROR (message shown) -> IDLE
```

`Listening...` is never shown merely because Start was pressed. A failed model
load, offline network, full disk, CUDA OOM or missing device produces a visible
error, logs `[ERROR] ...` in the transcript pane, and re-enables Start.

## Local tuning and per-device defaults

`audio_whisper/models.py` detects CUDA/VRAM, CPU cores and RAM, then recommends:

| Machine | Default model | Compute |
|---|---|---|
| CUDA ≥ 3.5 GB VRAM (e.g. GTX 1650 Ti 4 GB) | large-v3-turbo | `int8_float16` |
| CUDA 2–3.5 GB VRAM | small | `int8_float16` |
| CUDA < 2 GB VRAM | base | `int8_float16` |
| CPU ≥ 4 cores and ≥ 8 GB RAM | small | `int8` |
| weaker CPU | base | `int8` |

CUDA loading has a fallback chain (`small` → `base` → CPU) on CUDA OOM. These
are **memory-fit choices, not measured speed/accuracy claims** for your laptop.
Run the benchmark below to measure your own RTF/WER.

Streaming behaviour in `engines.py`:

- Energy-gated VAD cuts utterances at pauses; max segment ~15 s; ~0.3 s
  boundary overlap; emitted audio is transcribed once (no fixed sliding-window
  re-transcription). Boundary text is de-duplicated.
- `vad_filter=True`, `condition_on_previous_text=False`, `temperature=0`,
  `beam_size=2` for live use, `language=vi`, and `initial_prompt` built from the
  keyword box (capped ~200 tokens).
- Hallucination filter drops known phantom phrases, over-compressed output,
  low-confidence/no-speech segments and repeated n-grams.
- A bounded queue drops the oldest utterance when the machine falls behind, so
  latency stays bounded; the RTF indicator warns when RTF > 1.
- Changes apply per session. For a very slow CPU choose `base` or `tiny`; for a
  modern GPU `large-v3-turbo int8_float16` is the intended default.

PhoWhisper (VinAI, BSD-3-Clause original) is listed as an optional
Vietnamese-specialised model, but the upstream files are Transformers
checkpoints. Convert once, then select the local directory:

```bash
python3 -m pip install transformers ctranslate2
ct2-transformers-converter --model vinai/PhoWhisper-small \
  --output_dir ~/.local/share/audio-whisper/models/phowhisper-small
```

No accuracy advantage is claimed until measured on your audio.

## GPU / CUDA (v3)

Automatic compute-type selection is the default. The app asks `nvidia-smi` for
the card/CC/driver, asks ctranslate2 which types it reports for that device and
never hard-codes an fp16 type. A GTX 1080 Ti (Pascal, CC 6.1) therefore gets
`int8_float32` instead of failing on `int8_float16`.

| Card family | Compute capability | Profile | Compute type picked by Auto |
|---|---|---|---|
| Maxwell (GTX 750 Ti … 980 Ti) | 5.0–5.2 | `legacy_fp32` | `int8_float32` / `int8` / `float32` |
| Pascal (GTX 1050 … 1080 Ti) | 6.0–6.1 | `legacy_fp32` | `int8_float32` / `int8` / `float32` |
| Volta / Turing (V100, GTX 16/RTX 20) | 7.0–7.5 | `modern` | `int8_float16` when ctranslate2 reports it |
| Ampere / Ada (RTX 30/40, A100) | 8.0–8.9 | `modern` | `int8_float16`; `bfloat16` only if requested |
| Blackwell (RTX 50) | 12.0 | `blackwell` | `int8_float16`; needs driver 570.26+ (Linux) / 570.65+ (Windows), CUDA 12.8+ |
| No GPU / CC < 5.0 | — | `too_old` | CPU (`int8`) |

CUDA 12 + cuDNN 9 are required by ctranslate2 >= 4.5. CUDA 12 needs driver
Linux >= 525.60.13 (Windows ~>= 527.41). The CPU install is unchanged; the
NVIDIA runtime is a separate optional download.

**Windows**

```bat
python -m pip install -r requirements-gpu.txt
python -m audio_whisper.app
```

The app finds `site-packages\nvidia\cublas\bin` and `...\nvidia\cudnn\bin`
through the `nvidia` namespace package, calls `os.add_dll_directory` and adds
the same folders to `PATH` before the model loads. No manual DLL copying.

**Linux**

```bash
python3 -m pip install -r requirements-gpu.txt
python3 -m audio_whisper.app
```

The app preloads `libcublasLt.so.12`, `libcublas.so.12` and `libcudnn.so.9`
with `ctypes.CDLL(..., RTLD_GLOBAL)` because changing `LD_LIBRARY_PATH` after
start does not affect `dlopen`.

Use **Check GPU…** in Settings to see card, compute capability, VRAM, driver,
profile, chosen compute type, library folders found/missing and the exact
`pip install -r requirements-gpu.txt` command. Set **GPU index** for a
multi-GPU machine, and override **Compute type** only when you have a reason;
`Auto` is the default.

### GPU troubleshooting

| Message | Cause | Fix |
|---|---|---|
| “This GPU does not support the requested compute type” | An fp16 type was forced on Pascal/Maxwell | Use Auto, or `int8_float32`/`int8`/`float32` |
| “NVIDIA library cublas64_12.dll/libcublas.so.12 is missing” | CUDA 12 pip runtime absent (or wrong CUDA major) | `pip install -r requirements-gpu.txt`; check the paths in Check GPU |
| “The NVIDIA driver is too old (current … required …)” | Driver below the CUDA 12/Blackwell floor | Update the NVIDIA driver (525.60.13+/527.41+; Blackwell 570+) |
| “No usable NVIDIA GPU … or the card is older than compute capability 5.0” | No device, driver not loaded, or Maxwell-or-older | Select CPU; use a GTX 750 Ti/newer for GPU |
| “The GPU ran out of memory” | Model/beam too large for VRAM | Choose base/small or `int8`/`int8_float32` |

The app no longer says “CUDA/cuDNN unavailable or out of memory” for every
failure; each class above has its own message.

## Capture and raw transcript (v3)

v2 recorded and transcribed in one loop, so no audio was read while the model
ran. v3 separates them: a capture thread keeps reading continuously, chunks
are sample-indexed with ~1.5 s overlap, and a spill-to-disk queue never drops
one. A slow model only makes the backlog grow; the app shows
“running behind X s (N chunks waiting)” and suggests a smaller model or int8.

* Defaults: **10 s** local chunks, **30 s** API chunks (configurable). API
  chunks are sent in parallel (default **3**, bounded) and reassembled in
  order, with retries shown in the status bar. Expect up to one chunk of
  latency (about 10 s local, up to 30 s API) before text appears.
* The **Raw transcript** box shows every segment the model produced: chunk id,
  absolute time, text, `avg_logprob`, `no_speech_prob` and
  `compression_ratio`; a chunk with no segments prints a `0 segments` line
  with its RMS. Keywords are **highlighted only** — nothing is filtered out.
  Use **Save raw log…** and the **Auto-scroll raw log** toggle.
* For a device-level diagnosis enable **Save raw audio (debug)** and choose a
  folder: rotating, size-limited WAVs named
  `chunk-<id>-<start_sample>-<end_sample>.wav` are written per chunk.
* `scripts/recall_test.py` measures repeated-word recall per decoder
  configuration with a real tiny/base model; without a model/audio it prints
  and writes `NOT MEASURED` rather than claiming an improvement.

## Benchmark (RTF, and WER only with references)

```bash
python3 scripts/benchmark.py --help
python3 scripts/benchmark.py --audio-dir /path/to/wavs --models small,base
python3 scripts/benchmark.py --download-fleurs 5 --fleurs-dir /tmp/fleurs_vi
```

The report includes device, compute type, audio seconds, processing seconds,
RTF (`processing/audio`; lower is better), mean per-clip RTF, and WER/CER only
when a same-named `.txt` reference exists. `--install-missing` is required for
the benchmark to download a missing model; normal listening never does.

Test audio: **Google FLEURS `vi_vn`, CC-BY-4.0** (attribution required;
commercial use allowed). Cite Conneau et al., *FLEURS: Few-shot Learning
Evaluation of Universal Representations of Speech*. VIVOS is CC-BY-NC-SA and is
deliberately not used. Numbers from this script are the only accuracy/speed
claims this project makes.

### Measured on the reference VM (not the user's laptop)

Five FLEURS `vi_vn` test clips (54.66 s total), CPU int8, beam 2, language `vi`,
on the Linux reference VM (10 logical cores, 24 GB RAM, **no CUDA**):

| Model | RTF | x real-time | WER | CER |
|---|---|---|---|---|
| tiny | 0.114 | 8.8× | 39.68% | 23.95% |
| small | 0.463 | 2.2× | **16.67%** | **7.44%** |

`small` is 2.8× slower than `tiny` on this VM but cuts WER by more than half;
that is why `small` int8 is the CPU default for a ≥4-core/8 GB machine. Beam 1
was only ~2% faster with slightly worse WER, so live beam 2 is kept. These
numbers are **not** a GTX 1650 Ti/CUDA or Windows measurement, use only five
clips, and should be re-measured on the user's machine with the same command.
No claim is made for real-world accuracy beyond this cited sample.

## API engine — Groq and OpenAI-compatible

**Settings → Engine mode → API.** The Local engine remains the default.

### Groq

1. Paste one or more `gsk_...` keys (comma/space/newline separated).
2. Pick a model (`whisper-large-v3-turbo`, `whisper-large-v3`, …) or press
   **Fetch live model list** (uses `GET /openai/v1/models` with a static
   fallback).
3. Press **Start listening**.

Rotation is least-used (round-robin on ties) across keys. On HTTP 429 the key
enters cooldown using `Retry-After` / `x-ratelimit-reset-*` headers; on 401/403
it is disabled for the session. The **Key usage** line shows masked keys with
uses/successes/failures and remaining cooldown. Long audio is split below a
configurable upload limit (~8 MiB default; Groq's free limit is 25 MiB) with a
0.5 s overlap and de-duplicated boundary text. Retries use bounded exponential
backoff and never log keys.

### OpenAI-compatible

Enter the base URL (e.g. `https://api.openai.com`, `http://localhost:8000`), the
API key and the model name. The client posts multipart audio to
`<base>/v1/audio/transcriptions` (an existing `/v1` suffix is respected).

### Key storage

- OS keyring via `keyring` when available (`audio-whisper` service);
- otherwise `${XDG_CONFIG_HOME:-~/.config}/audio-whisper/secrets.json`
  (Windows `%APPDATA%`) with directory `0700` and file `0600`.
- The GUI masks keys (password fields); logs show only masked forms.
- **Tests never use real keys or spend money**: HTTP is injected and mocked.

## Virtual sound card (route Zoom/Meet audio silently)

### Linux (PulseAudio or PipeWire)

Open **Settings → Virtual sound card → Create virtual sound card**. The app runs:

```bash
pactl load-module module-null-sink sink_name=AudioWhisper_Virtual \
  sink_properties=device.description=AudioWhisper_Virtual rate=48000 channels=2
```

Then:

1. In Zoom/Meet choose **AudioWhisper_Virtual** as the speaker.
2. In audio-whisper choose **AudioWhisper_Virtual.monitor** as the audio device.
3. The meeting is transcribed but not played to your speakers (silent capture).

An optional **Monitor passthrough** checkbox (off by default) loads
`module-loopback` so you can hear it too. **Remove** unloads the module.
Leftovers are cleaned with `cleanup_virtual_cards()`.

To recreate the sink at login, add the drop-in shown by
`persistent_config_snippet()`:

```text
~/.config/pipewire/pipewire-pulse.conf.d/50-audio-whisper-virtual.conf
```

For classic PulseAudio, add `pulse_default_pa_line()` to `default.pa`. These are
opt-in; the app does not edit your audio configuration automatically.

### Windows

Windows cannot ship an unsigned virtual driver. audio-whisper **detects**
VB-CABLE/VoiceMeeter endpoints and shows guidance. Install VB-CABLE yourself
from the official site (<https://vb-audio.com/Cable/>, donationware), reboot,
set Zoom/Meet's speaker to **CABLE Input (VB-Audio Virtual Cable)**, and select
**CABLE Output** in audio-whisper. Silent capture is still the default. The app
never bundles, silently downloads or installs a driver.

**Windows status: NOT_LIVE_VERIFIED** — the recipe and detection are delivered,
but no real Windows hardware run was performed here.

## Tests

The suite is headless and uses fakes/mocks (no GPU, microphone, keys or
network):

```bash
QT_QPA_PLATFORM=offscreen python3 -m pytest -q
```

Covered areas:

- v1/v1.1: matcher, alerts/3-ring cap, stats/CSV, WAV loading, real `tiny`
  transcription when a model is available, capture chunking, backend dispatch
  by `sys.platform`, GUI idle/error recovery.
- v2 models: registry/aliases, per-device defaults, bundled/user resolution,
  explicit installer progress, cancellation and cleanup, CLI.
- v2 engines: masked keys/keyring/0600 file, least-used rotation, 429
  Retry-After cooldown, auth-failure skip, mocked Groq/OpenAI HTTP, model-list
  fallback, chunking, hallucination filter, prompt/overlap, VAD and backpressure,
  offline-only local loading and CUDA-OOM fallback.
- v2 virtual audio: mocked `pactl` create/remove/passthrough, persistent
  snippets, Windows detection/guidance without any `pactl` call.
- v2 GUI/state: Downloading/Loading/Opening/Listening transitions, progress and
  Cancel visibility, errors back to idle, Settings/API fields, virtual card
  panel, RTF text, benchmark math/`--help`.

Tests write only to pytest `tmp_path`; tracked screenshots are not modified
unless you opt in:

```bash
AUDIO_WHISPER_SCREENSHOT_DIR=docs/screenshots \
  QT_QPA_PLATFORM=offscreen python3 -m pytest tests/test_gui_offscreen.py -k feed_transcript
```

## Offscreen screenshots

Reference images live in `docs/screenshots/`:

- `main_v2.png` — main window with progress/RTF/transcript;
- `progress_v2.png` — `Downloading model ...` with progress and Cancel;
- `settings_v2.png` — Settings tab with engine mode, masked Groq/OpenAI fields;
- `virtual_card_v2.png` — virtual sound card panel (Linux create/remove,
  passthrough off).

Regenerate without touching tracked files first by rendering to a scratch dir:

```bash
QT_QPA_PLATFORM=offscreen python3 scripts/capture_screenshot_v2.py \
  --output-dir "$AGENTOS_SCRATCH/screenshots"
```

## Troubleshooting

- **"Model ... is not installed locally"** — this is intentional: listening
  never downloads. Click **Install model (offline)** or run
  `python3 -m audio_whisper.models install small`. Check
  `python3 -m audio_whisper.models where`.
- **Download failed / offline** — the installer needs `huggingface_hub` and
  `tqdm`. Set `AUDIO_WHISPER_MODELS` to a writable directory, or copy a CT2
  model directory there. Cancel removes the partial download.
- **CUDA OOM / cuDNN missing** — choose CPU, use `small`, or install the NVIDIA
  CUDA 12/cuDNN 9 runtime. The engine retries the fallback chain, then shows the
  error and returns to idle.
- **Still slow** — run the benchmark. On a 4 GB GTX 1650 Ti prefer
  `large-v3-turbo int8_float16`; if it does not fit, `small int8`. On CPU use
  `small`/`base` int8 and close other CPU-heavy apps. RTF > 1 means the machine
  is behind real-time; the queue drops old audio rather than growing.
- **Too many false matches** — raise the match threshold or use longer,
  distinctive keywords. The initial prompt biases Whisper but cannot guarantee
  recognition.
- **No devices / no monitor source** — check `pactl info`,
  `pactl list short sources | grep monitor`, and `pactl get-default-sink`; press
  **Refresh devices**. On Windows verify the default speaker is active.
- **Virtual card not listed** — install `pulseaudio-utils`, ensure
  PulseAudio/PipeWire is running, press **Refresh**. On PipeWire, the null sink
  is created through `pactl`; persistent recreation needs the drop-in above.
- **Hear nothing from Zoom while using the virtual card** — that is the default
  (silent capture). Enable **Monitor passthrough** only if you want to hear it.
- **Windows virtual cable** — install VB-CABLE from the official link, reboot,
  then select **CABLE Output** in the app. The app does not install drivers.
- **Groq 429 / all keys cooling down** — wait for the shown cooldown, add more
  keys, or switch model. Auth failures disable the key for the session.
- **Keys were saved but not shown** — keys are masked by design; press Save
  again to replace them. Never share the 0600 `secrets.json`.
- **PyQt6 xcb plugin error** — install `libegl1`, `libxkbcommon-x11-0`,
  `libgl1`; on headless machines use `QT_QPA_PLATFORM=offscreen`.
- **No notification daemon** — transcription/statistics still work; install a
  desktop notification service if you need popups.
- **Windows build** — see `packaging/README.md`; Windows behaviour is
  NOT_LIVE_VERIFIED until tested on real hardware.

## Project layout

```
audio-whisper/
├── audio_whisper/
│   ├── app.py             # entry point + strict error/stop handling
│   ├── gui.py             # PyQt6 window, progress, settings, virtual card
│   ├── state.py           # Qt-free honest listening state machine
│   ├── models.py          # registry, per-device defaults, offline installer
│   ├── engines.py         # Local/Groq/OpenAI-compatible, key pool, VAD
│   ├── virtual_audio.py   # pactl null sink + Windows cable guidance
│   ├── audio.py           # backend dispatch by sys.platform
│   ├── audio_capture.py   # PulseAudio/PipeWire/WASAPI capture
│   ├── transcriber.py     # v1 faster-whisper wrapper (kept for compatibility)
│   ├── matcher.py         # accent-insensitive fuzzy matching
│   ├── alerter.py         # notification + max-3-ring bell
│   ├── stats.py           # statistics and CSV
│   └── assets/bell.wav
├── scripts/
│   ├── benchmark.py                 # RTF/WER benchmark
│   └── capture_screenshot_v2.py     # offscreen reference screenshots
├── packaging/             # Linux .deb/AppImage, Windows PyInstaller+Inno
├── .github/workflows/ci.yml
├── docs/screenshots/
├── tests/
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Packaging status

Linux wheel/sdist and `.deb` recipes are buildable on the reference VM. Windows
PyInstaller/Inno Setup recipes and CI are delivered but marked
**NOT_LIVE_VERIFIED**. No unsigned kernel/driver is shipped. VB-CABLE remains
donationware, installed only by the user from the official site.

## Accuracy and speed claims

The only measured numbers in this README are the five-clip FLEURS `vi_vn`
reference-VM table above (CC-BY-4.0, CPU only). They are not a promise for the
GTX 1650 Ti, Windows or other CPUs. Use `scripts/benchmark.py` with FLEURS
`vi_vn` or your own licensed audio to measure before/after changes; the script
prints WER/CER only when references are present.

## License

Copyright (C) 2026 MHP0920. This program is free software under the
**GNU General Public License v3.0 or later** (see `LICENSE`); it comes with no
warranty. The GUI uses PyQt6, which is GPL v3. Model weights are downloaded/installed
separately and keep their own licences: Whisper and common CTranslate2
conversions are MIT; PhoWhisper originals are BSD-3-Clause. Check each model
card before redistributing a bundle.

---

## v5: noisy keyword/name detection, presets and alerts

### Model presets
The Advanced preset list now includes:

* **Giọng nói / Zoom** — PhoWhisper CT2 (large on GPU; medium on a CPU with
  ≥ 8 GB RAM, small below that) with VAD **on**. Best first choice for noisy
  rooms and Zoom speech.
* **Nhạc** — VietLyrics `whisper-{small,medium,large-v2}-vietnamese-lyrics-transcription`
  converted to CTranslate2, VAD **off** (the user's measurement showed VAD
  removing chorus segments). No vocal separation is performed.
* **Whisper gốc** — the original Whisper models remain selectable.

Weights are **not bundled**. Open the in-app model download button (progress
and Cancel are supported) and, for the music models, let it run
`ct2-transformers-converter`; selecting the converted directory is enough.
Licences are recorded in `audio_whisper/presets.py` (`LICENCE_CHECK_DATE =
2026-12-11`): PhoWhisper follows the upstream BSD-3-Clause card, VietLyrics is
Apache-2.0 (verified on the `kelvinbksoh/...` HF card), original Whisper is MIT.

### Noisy names and partial matching
The keyword box takes one keyword per line; the old comma/semicolon list still
works. Aliases and an explicit partial width are declared after `|`:

```
Cao Minh Quốc Thái | alias: anh Tèo; Thái | partial=2
```

`alias:`/`aliases:` accepts several values separated by `;` or `,`.
`partial=N` keeps only N adjacent syllables required; `partial=0` disables
partial matching. Without `partial=`, a keyword longer than two syllables keeps
the default last-two/any-two rule, exactly as before. Lines without `|` behave
exactly like the previous plain keywords. The same parser is
`parse_keyword_specs()` in `audio_whisper/matcher.py`; hotwords, raw
highlighting and the matcher consume canonical names and aliases only, never
the `alias:`/`partial=` option text. The keyword box shows the syntax in its
placeholder and tooltip.

A multi-syllable proper name (for example `Cao Minh Quốc Thái`) matches the last
two syllables or any two adjacent syllables: `quốc tài`, `quốc thái` and
`em cao mình` are accepted. Vietnamese tone-only differences are a slight
penalty, confusable onsets/rhymes (t/th, tr/ch, d/gi/r, s/x, n/ng, -nh/-n,
ai/ay, …) are a smaller penalty than unrelated syllables, and `cô gái` still
rejects `có gì cả` and `con gái`. The match table shows **xác nhận / có thể /
bỏ qua** and per-source scores.

Optional `hotwords` (default ON only for proper names) bias the decoder; a
sanitiser removes prompt leakage so hotwords are never printed as transcript
text. Hotwords can still be disabled in Advanced settings.

### Discord webhook (alerts on confirmed matches)
1. In Discord open the target channel → **Edit Channel → Integrations →
   Webhooks → New Webhook**.
2. Give it a name/channel, then **Copy Webhook URL**.
3. Paste it into audio-whisper (or call
   `MainWindow.set_discord_webhooks([...])`). Use **Test** to send a sample.
4. Keep the URL secret: it is a credential. Logs and error messages show only a
   masked URL. The notifier obeys **5 requests / 2 s per webhook**, honours
   `Retry-After` on HTTP 429, coalesces nearby matches, never blocks capture,
   and can attach a short WAV (≤ 8 MB). Alerts are sent for `xác nhận`; enable
   `send_possible` to also send `có thể`.
Discord rate-limit documentation (checked 2026-12-11):
https://discord.com/developers/docs/topics/rate-limits

### Optional third-party STT verification (default OFF)
Local matching is always primary. If a local score is in the grey zone
(default `0.6 ≤ score < threshold`), you may optionally send a **10-second
clip** (−3 s/+3 s around the suspect word, padded to the provider minimum) to
providers you explicitly enable. Verification is **off by default** and
requires **both** an API key **and** an explicit consent flag. Failed/timed-out
providers are excluded from the weighted fused score.

| Provider | Key / setup | Free tier (checked 2026-12-11) |
|---|---|---|
| Groq | Create a key at https://console.groq.com/keys ; model `whisper-large-v3` via the OpenAI-compatible `/audio/transcriptions` endpoint | Free plan whisper-large-v3: 20 RPM, 2K requests/day, 7.2K audio-seconds/hour, 28.8K audio-seconds/day (organisation-level). Limits page: https://console.groq.com/docs/rate-limits |
| Google Speech-to-Text | Enable the Speech-to-Text API in a Google Cloud project and create an API key (or use OAuth/service-account credentials through a plugin) | v1 Standard: 0–60 minutes/month free per account (with or without data logging); V2 is paid from the first minute. Pricing: https://cloud.google.com/speech-to-text/pricing |
| Azure Speech | Create a Speech resource, copy **Key** and **Region**; vi-VN phrase list is sent as a hint | Free F0: **5 audio hours/month** real-time transcription (shared Standard/Custom; batch not supported). Pricing: https://azure.microsoft.com/en-us/pricing/details/cognitive-services/speech-services/ |

Quota counters persist in a JSON file (audio seconds/day, /month,
requests/minute) and stop at 90 % of the configured free allowance by default,
with a warning near the limit. Keys are masked in logs and are never written to
the transcript/CSV. Quotas/rates change: re-check the links above and adjust the
limits in the app.

**Privacy warning:** third-party verification sends a short recording of your
meeting/system audio to Groq, Google or Azure. Only enable it with the consent
of all participants and with your organisation's permission. Leaving it OFF
keeps all audio local. Do not commit keys or webhook URLs to the repository.

### GUI controls added by the wiring pass
Everything above is reachable from **Settings** (no config file editing):

* **Third-party STT verification**: privacy warning, a consent checkbox
  (default **OFF**), per-provider enable + masked password key fields for
  Groq / Google / Azure (Azure region too), grey-low/possible/confirm
  thresholds, per-source weights, and optional quota caps (seconds/day,
  seconds/month, requests/minute). Counters persist at
  `~/.local/share/audio-whisper/verify-quota.json` (Windows:
  `%LOCALAPPDATA%\audio-whisper\verify-quota.json`) and the status line says
  whether verification is active and which providers would be contacted.
  Verification only runs for `có thể` matches and only with consent plus at
  least one enabled provider with a key. A failed provider is excluded from the
  fused score and shown as `name (failed)` in the Keyword table; its error is
  logged with the key and URL secrets redacted.
* **Streaming & denoise**: `Fixed chunks (default)` or
  `Streaming LocalAgreement-2 (<=30 s buffer, 1.5 s update)`, plus the
  default-OFF denoise toggle. The `audio_whisper.denoise` module is imported
  only when the worker starts with the toggle on.
* **Discord alerts**: one webhook URL per line (masked preview, never logged),
  optional "send/alert `có thể`", optional evidence-WAV attach, **Apply
  webhooks** and **Gửi thử** (test) buttons. The start-up pass and every change
  rebuild the notifier through `set_discord_webhooks`.

Level gating: `xác nhận` fires the bell, Discord, statistics and CSV; `có thể`
does so only when the "send/alert `có thể`" switch is on; `bỏ qua` is shown in
the Keyword table with per-source scores but never alerts or counts. Streaming
tentative text is displayed in the live status line and matched for preview
only — it is never counted, so committed repetitions are not double-counted.

Raw transcript stays honest: each excluded window shows its reason
(`no_segments`, `no_speech_prob`, `avg_logprob`, `compression_ratio`,
`hallucination_rule` or `loop`) as `[drop: …]` with rms and segment counts, and
a suspected loop is labelled and counted once instead of once per repeat.
Proving tests: `tests/test_mission_d_wiring.py` (real `MainWindow`,
`ListeningWorker`, `StreamingCapturePipeline`; HTTP/denoiser fakes only), plus
the existing `test_raw_entry_shows_drop`/`test_loop_is_labelled_and_counted_once_in_merger`.

### Offline evaluation
`python3 tools/eval_offline.py --synthetic --mock --out /tmp/aw-eval` builds
synthetic samples (TTS Vietnamese mixed with cafe/street noise at SNR
10/5/0 dB when espeak-ng is available) and writes WER/CER, keyword recall and
false-positive cells for model × preset × denoise × STT. Real models/providers
are never called from CI and are written as `NOT MEASURED`.

### Honest limitations
No claim is made that noisy speech is always caught. Real-model accuracy on the
user's GTX 1080 Ti, live Zoom/loopback audio, Discord delivery and third-party
providers are `NOT LIVE VERIFIED` in this candidate; see
`docs/REPORT_v5.md`.
