# Mission report — D1..D7 Windows PyInstaller defects (candidate, NOT_LIVE_VERIFIED for Windows/GPU)

Base: `dfea0a72fbd108825df59656f8e92e4a45a0d5ff` (audio-whisper subtree, source-only worktree).
Verification host: Linux guest, Python 3.13.5, PyQt6 offscreen; no NVIDIA GPU, no
`df`/torch, no `faster_whisper` (the existing real-model test is skipped).  Nothing
here is a live claim about Windows 11, WASAPI loopback or real CUDA execution:
all Windows/GPU-only behaviour is **NOT_LIVE_VERIFIED** and is listed in
`docs/WINDOWS_MANUAL_CHECKLIST.md`.

## Summary of changes (authorized frozen-hash updates included)

- `audio_whisper/gui.py`: classification of permanent vs transient worker errors,
  worker stop + one report on permanent errors, non-blocking transient status/transcript
  handling, Start/Stop derived from the real worker, H1 race/stale-state guards, denoise
  availability lock/install hint/saved-config auto-off, match kind + matched/total
  syllables ("partial 2/7") without whole-keyword 100% rendering, running-behind context.
- `audio_whisper/app.py`: dialog once for permanent errors, CPU/int8 fallback offer once
  on GPU-library failure, `--smoke-test` log + exit code in `main`, state-machine cleanup
  on worker finish.
- `audio_whisper/denoise.py`: cached `denoise_available()` probe and no-chunk-to-denoiser
  guard with original line layout preserved for Mission F facts citations.
- `audio_whisper/gpu_setup.py`: frozen-aware `discover_nvidia_libs` (exe dir, `_internal`,
  `sys._MEIPASS`) and clear missing-DLL message naming searched dirs + remedies.
- `packaging/hidden_imports.py` (new shared list), `packaging/standalone/audio-whisper.spec`,
  `packaging/windows/audio-whisper.spec`, `packaging/standalone/build_windows.ps1`,
  `packaging/standalone/entry.py`, `packaging/standalone/BUILD.md`.
- `tools/lag_harness.py` (new); tests `tests/test_d1_worker_errors.py` ...
  `tests/test_d7_no_posix_only_imports.py` and `tests/test_d6_lag.py`.
- `eval/mission_f/frozen_hashes.json`: `authorized_changes` and new sha256 for
  `app.py`, `denoise.py`, `gpu_setup.py`, `gui.py` only; `matcher.py` unchanged
  (`diff $AGENTOS_SCRATCH/matcher_base.py audio_whisper/matcher.py` empty).

## Failing-first and after evidence (guest `$AGENTOS_SCRATCH/dN_*.txt`)

Before outputs were captured on the unmodified base tree; after outputs on the final
candidate tree.  Both runs used `QT_QPA_PLATFORM=offscreen python3 -m pytest -q`.

| Defect | Reproducing tests | Before (base) | After (candidate) |
|---|---|---|---|
| D1 worker errors / H1 race / continuous failures | `tests/test_d1_worker_errors.py:144,158,171,212,247,312` | 9 failed, 1 passed | 10 passed |
| D2 optional DeepFilterNet lock | `tests/test_d2_denoise_availability.py:55,71,95,113,152` | 5 failed | 5 passed |
| D3 frozen CUDA DLL discovery / CPU offer | `tests/test_d3_gpu_libs.py:43,66,82,106,188` | 5 failed | 5 passed |
| D4 shared hidden imports / smoke test / console | `tests/test_d4_packaging.py:14,36,47,65,86,103,128` | 7 failed (timeouts on base GUI event loop) | 7 passed |
| D5 partial row display/matched syllables | `tests/test_d5_partial_display.py:51,64,95` | 2 failed, 1 passed | 3 passed |
| D6 behind context + timing harness | `tests/test_d6_lag_diagnosis.py:36,71`, alias `tests/test_d6_lag.py` | 2 failed | 4 passed + alias 2 passed |
| D7 POSIX-only blocked imports + mutation self-check | `tests/test_d7_no_posix_only_imports.py:92,98` | 2 passed (no unguarded import remained; mutation self-check catches injected `import resource`) | 2 passed |

Final full suite on the guest from `audio-whisper/`:
`QT_QPA_PLATFORM=offscreen python3 -m pytest -q` ->
**611 passed, 1 skipped, 43 warnings in 130.00s** (skip is the existing
real faster-whisper model test because faster-whisper is not installed on the
Linux guest).  `python3 eval/mission_f/check_frozen.py` -> `"passed": true`
(39 files checked, `modified: []`, `extra: []`, `missing: []`).
`python3 eval/mission_f/check_facts_job0.py` -> exit 0 (all eight facts held).

### D1 — root cause and fix evidence

Base `gui.py MainWindow._on_error` called `state_machine.fail` and `_set_idle()`
without stopping the worker; `app.py` opened a modal `QMessageBox.warning` on every
error.  Now permanent errors are classified (`gui.py:192` `is_permanent_worker_error`),
`ListeningWorker._emit_chunk_error` (`gui.py:620`) sets `_stop` and reports once, and
`MainWindow._on_error` (`gui.py:3043`) stops the worker, reports once, and keeps Start
locked while the old worker is still running (`gui.py:2790` `_sync_listening_buttons`).
Transient `Chunk N failed:` errors stay in LISTENING, update status bar + one `[ERROR]`
transcript line, and never dialog.  Offscreen fake-worker tests cover permanent
`ImportError`/missing-DLL/model-load/not-installed, transient retry, H1 race, stale
`LISTENING`, and a continuously failing fake `QThread` (<=1 dialog, Stop works).

### D2 — root cause and fix evidence

`denoise.py` raised `RuntimeError("DeepFilterNet is not installed...")` per chunk
because the optional dependency was never probed at startup.  `denoise_available()`
(`denoise.py:59`) probes/caches `df`; `gui.py:1911` (`_configure_denoise_availability`)
disables the checkbox with tooltip/status `pip install deepfilternet` (optional, pulls
torch, not bundled); `gui.py:1939` (`_apply_saved_config`) auto-turns saved `denoise=on`
off and reports once.  `apply_denoise` (`denoise.py:38`) and worker `_apply_denoise`
(`gui.py:595`) never call `load_denoiser`/`apply_denoise` without `df`, still transcribe
the raw chunk, and the worker auto-disables + reports once (`gui.py:605`).  Tests block
`df` via `sys.modules['df'] = None`.

### D3 — root cause and fix evidence

`gpu_setup.discover_nvidia_libs` only used `importlib.util.find_spec('nvidia')`, which
is unreliable in a PyInstaller onedir build; missing `cublas64_12.dll` produced a
per-chunk error.  `_frozen_library_directories` (`gpu_setup.py:489`) adds `sys._MEIPASS`,
the executable directory and `_internal` when `sys.frozen`; `discover_nvidia_libs`
(`gpu_setup.py:562`) scans those flat dirs for `cublas64_12*.dll`/`cudnn*.dll` (and
`.so` on Linux); `describe_error` (`gpu_setup.py:866`) names searched directories and
remedies (`requirements-gpu.txt`, `AUDIO_WHISPER_GPU=1`/`build_windows.ps1 -Gpu`, CPU).
The GUI offers CPU/int8 once via `app.py:145` `_offer_cpu_fallback` and `app.py:161`
`_switch_to_cpu_int8`; missing DLL is classified permanent and does not repeat per chunk.
Specs bundle `nvidia.cublas`/`nvidia.cudnn`/`nvidia.cuda_nvrtc` with
`collect_dynamic_libs(..., destdir=".")` when `AUDIO_WHISPER_GPU=1`; `build_windows.ps1`
installs `requirements-gpu.txt` with `-Gpu`.  Real CUDA loading on the user's Windows 11
GTX 1650 Ti is **NOT_LIVE_VERIFIED** (fake-directory tests only on Linux).

### D4 — root cause and fix evidence

Standalone spec lacked Windows hidden imports and the Windows smoke test used `& $Bin`
(no reliable exit code with a windowed build).  One shared list lives in
`packaging/hidden_imports.py` and both specs load `HIDDEN_IMPORTS`
(`packaging/standalone/audio-whisper.spec:53`, `packaging/windows/audio-whisper.spec:33`);
both support `AUDIO_WHISPER_CONSOLE=1` -> `console=CONSOLE` (spec line 74).
`build_windows.ps1` has `-Gpu`/`-Console`, installs `requirements-gpu.txt` when GPU, and
runs `Start-Process -FilePath $Bin -ArgumentList '--smoke-test' -Wait -PassThru`
(`build_windows.ps1:33`) checking `$Smoke.ExitCode -ne 0` and the smoke log.
`entry.py` and `app.py:183` `run_smoke_test` write a log file (default
`%TEMP%\audio-whisper-smoke-test.log` or `AUDIO_WHISPER_SMOKE_LOG`), print its path,
and return 0/1.  `BUILD.md` documents concrete `cmd.exe` commands.

### D5 — root cause and fix evidence

The matches table only showed a whole-keyword similarity percentage, so a partial
fragment at 100% looked identical to a full match.  The table now has `Match kind` and
`Matched syllables` columns after Feedback (`gui.py:3612` `_match_display_fields`,
`gui.py:3663` `_add_match_row`) showing e.g. `partial 2/7` and `2/7` for
`vậy là lần cuối đi bên nhau` matched by `bên nhau` with `partial=2`; partial
similarity renders as `partial 2/7 (1.00)` instead of `100.0%`.  The keyword tooltip
explains `partial=N: N adjacent syllables of the keyword suffice`.  Matcher scoring
and defaults were not changed.

### D6 — timing numbers, root cause and running-behind context

Harness: `tools/lag_harness.py` run on the guest with
`QT_QPA_PLATFORM=offscreen python3 tools/lag_harness.py --iterations 30 --out $AGENTOS_SCRATCH/lag_table.json`
(outputs saved in `$AGENTOS_SCRATCH/lag_table.json` and `lag_table.txt`).
Audio: `tests/assets/sample_en.wav` (4.67175 s); keyword
`vậy là lần cuối đi bên nhau` with `partial=0` vs `partial=4`; transcript contains a
full occurrence and a partial-only occurrence.  **Limitation:** the transcribe stage
uses the deterministic offline/fake engine (no Whisper weights downloaded, so real
GPU/CPU ASR latency is NOT_LIVE_VERIFIED); match, runtime/cascade and evidence write
are the real code paths.

| partial | stage | median ms | p95 ms | matches | cascade_calls | runtime_detections |
|---:|---|---:|---:|---:|---:|---:|
| 0 | transcribe | 0.0462 | 0.0749 | 30 | 30 | 30 |
| 0 | match | 0.8628 | 0.9660 | 30 | 30 | 30 |
| 0 | runtime_cascade | 2.1288 | 2.2489 | 30 | 30 | 30 |
| 0 | evidence | 0.5154 | 0.6277 | 30 | 30 | 30 |
| 4 | transcribe | 0.0509 | 0.0870 | 60 | 60 | 60 |
| 4 | match | 8.1011 | 16.5461 | 60 | 60 | 60 |
| 4 | runtime_cascade | 27.3865 | 62.2013 | 60 | 60 | 60 |
| 4 | evidence | 0.6011 | 0.8287 | 60 | 60 | 60 |

Root cause (with numbers): `partial=4` makes the enhanced matcher scan partial-run
windows (`_enhanced_windows`), so the match stage median rises **0.863 ms -> 8.101 ms
(9.4x; p95 0.966 -> 16.546 ms)**.  The transcript also produces **2x** as many matches
(30 -> 60), and each match enters `runtime.score_transcript` and `cascade.run`
(30 -> 60 cascade calls), amplifying runtime_cascade median **2.129 ms -> 27.387 ms
(12.9x; p95 2.249 -> 62.201 ms)**.  Evidence writing (0.515 -> 0.601 ms) and the fake
transcribe stage are negligible; no dedupe defect and no partial=0 anomaly were found,
so this is recorded as algorithmic workload, not a guess-fix.  Independently,
`gui.py:3453` `set_behind` now includes `device=`, `model=`, `compute=` and
`sources=` (1 loopback, 2 with mic) in the behind message, tested offscreen.

### D7 — POSIX-only import guard

The package and `eval/mission_e`/`eval/mission_f` modules import with `resource`,
`fcntl`, `pwd`, `grp`, `termios` blocked (`sys.modules[name] = None`) in a subprocess;
the test also injects a temp module with top-level `import resource` and asserts the
importer rejects it (mutation self-check).  Existing guards in `cascade.py`,
`diagnose.py`, `run_eval.py` were sufficient; no new unguarded POSIX import was added.

## Unverified items and why

- Building/running the Windows `.exe`, the Windows `--smoke-test` exit code/log, WASAPI
  loopback, and the real GTX 1650 Ti CUDA load (`cublas64_12.dll`/cuDNN): requires a
  Windows 11 + NVIDIA host; only recipe/text/fake-directory tests ran on Linux ->
  **NOT_LIVE_VERIFIED**.
- Real DeepFilterNet (`df`) denoising and the install hint path with an actual
  `pip install deepfilternet`: `df`/torch are not installed on the guest -> UI/guard
  behaviour is tested with blocked import; actual denoising stays **NOT_LIVE_VERIFIED**.
- Real faster-whisper transcription: not installed on the guest (existing test skipped);
  D6 transcribe timing comes from the stated fake engine -> **NOT_LIVE_VERIFIED**.
