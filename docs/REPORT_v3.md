# audio-whisper v3 — Part A + Part B report

Combined report for both parts. Part A and Part B are separate source sets with
their own tests; Git commits are controller-owned in this source-only sandbox.

## Part A — GPU / CUDA

### Implemented

* `audio_whisper/gpu_setup.py` — `nvidia-smi` parsing (name, compute capability,
  driver, VRAM; timeout and failure tolerated), `ctranslate2.get_cuda_device_count`
  / `get_supported_compute_types`, five profiles (`modern`, `legacy_fp32`,
  `too_old`, `blackwell`, `driver_too_old`), `choose_compute_type` from the
  reported set, NVIDIA namespace-package library discovery (`nvidia/*/bin` on
  Windows, `nvidia/*/lib` on Linux via `__path__`/submodule search locations),
  `os.add_dll_directory` + `PATH` on Windows, `ctypes` `RTLD_GLOBAL` preload on
  Linux, and five distinct error messages.
* `engines.py` / `models.py` route compute selection through `gpu_setup`;
  there is no hard-coded fp16 compute type and no generic
  “CUDA/cuDNN unavailable or out of memory” message.
* GUI: **Check GPU…** dialog (card, CC, VRAM, driver, profile, compute type,
  library folders/found/missing, limits, install command + Copy), GPU index
  selector and an Auto-by-default compute-type field.
* `requirements-gpu.txt` (nvidia-cublas-cu12, nvidia-cudnn-cu12==9.*, ~1.3 GB).
  `requirements.txt` is unchanged for CPU installs.
* Temporary hotfix: the LKG checkout did not contain
  `audio_whisper/_compute_guard.py` or an `AUDIO_WHISPER_COMPUTE_GUARD` block in
  `__init__.py`; both are absent and a test proves importing `audio_whisper`
  does not patch `faster_whisper.WhisperModel.__init__`.

### Verified by mock / unit test (guest, no GPU)

`tests/test_gpu_setup.py` — 46 passed:

* `test_profile_matrix_linux`, `test_profile_matrix_windows` — CC 5.2/6.1/7.0/
  7.5/8.6/8.9/12.0 with sufficient and insufficient drivers;
  `test_too_old_and_no_gpu_are_cpu_profiles`,
  `test_driver_version_comparison_with_different_part_counts`.
* `test_pascal_never_gets_float16_compute_types`,
  `test_choose_compute_type_prefers_ctranslate2_reported_types`,
  `test_bfloat16_only_for_cc8_and_newer`,
  `test_explicit_float16_is_honoured_only_when_supported`,
  `test_downgrade_logs_requested_used_and_supported`.
* `test_detect_gpus_parses_nvidia_smi_and_compute_types`,
  `test_detect_gpus_no_gpu`, `test_detect_gpus_survives_nvidia_smi_failure`,
  `test_detect_gpus_missing_compute_cap_old_driver`.
* `test_discover_windows_libraries_on_fake_tree`,
  `test_discover_linux_libraries_on_fake_tree`,
  `test_discover_missing_library_names_it_and_searched_dirs`,
  `test_namespace_package_uses_path_not_file`,
  `test_load_windows_uses_add_dll_directory_path_and_loader`,
  `test_load_linux_preloads_cublaslt_before_cublas`,
  `test_load_reports_missing_library_without_raising`.
* `test_error_classes`, `test_five_distinct_error_messages`,
  `test_generic_cuda_message_is_gone`.
* `test_compute_guard_hotfix_removed`,
  `test_import_does_not_patch_faster_whisper`.
* `test_engines_and_models_have_no_hard_coded_int8_float16`,
  `test_models_pascal_selection_uses_int8_float32`,
  `test_models_turing_still_gets_int8_float16`.
* `test_check_gpu_dialog_and_controls_offscreen`,
  `test_requirements_gpu_exists_and_cpu_requirements_unchanged`.

## Part B — continuous capture and raw transcript

### Implemented

* `audio_whisper/capture_pipeline.py` — sample-indexed `ContinuousCapture`
  with configurable chunk/overlap (10 s local, 30 s API by default), a
  spill-to-disk `ChunkSpool` that never drops, an ordered `TranscriptMerger`
  with word-level overlap de-duplication (same word, inside the overlap,
  < 0.3 s), `RawTranscriptEntry` formatting, `RawAudioRecorder` rotating WAVs
  with sample indices, `TranscribeParams` as the single decoder-parameter
  definition, and `TranscriptionWorker` with bounded parallel API processing
  and retries.
* GUI: gapless producer/consumer worker, raw transcript box (chunk id,
  absolute time, text, avg_logprob, no_speech_prob, compression_ratio,
  0-segment RMS lines), keyword highlighting without filtering, save-log,
  auto-scroll, “behind X s (N chunks waiting)”, raw-audio folder, chunk/API
  settings.
* `scripts/recall_test.py` — per-config repeated-word recall measurement;
  writes `NOT MEASURED` when no audio/model is available.
* README GPU/CUDA and capture sections; this report.

### Verified by mock / unit test (guest, no GPU)

`tests/test_capture_pipeline.py` — 14 passed:

* continuity/no-gaps, spill-to-disk no-drop, 3×-slow model backlog with all
  chunks processed, ordered merge and overlap de-dup, genuine repeats kept,
  boundary word at 10 s and 30 s cuts counted once;
* raw entry metrics and 0-segment RMS, behind indicator, params defaults and
  light-VAD opt-in, API bounded parallelism + ordered reassembly + retry;
* raw-audio WAV rotation with sample indices, offscreen raw-transcript GUI
  (highlight without filtering, save log, behind label, defaults, raw audio);
* recall script `--help`, `--models` and `NOT MEASURED` output.

Full guest suite: **221 passed, 1 skipped** (the skip is the pre-existing
faster-whisper model download test). No tracked file is written by the tests.

## NOT verified on real hardware / real speech

The following are **expected per documentation**, not measured here:

* Windows + GTX 1080 Ti (Pascal CC 6.1) with real `nvidia-smi`, DLL loading and
  int8_float32 transcription. The guest has no GPU, no NVIDIA driver and no
  faster-whisper installation.
* Linux Pop!_OS/PipeWire GPU mode (`libcublas.so.12` loading) on a real card.
* RTX 50 (Blackwell CC 12.0) driver/CUDA 12.8 behaviour.
* Real repeated-word recall. `scripts/recall_test.py` reported
  **NOT MEASURED** in this environment because faster-whisper and a tiny/base
  model are not installed; no “no more lost words” claim is made.
* Real 10 s/30 s latency with a live audio device; the queue/merge behaviour is
  tested with a fake source and a 3×-slow fake model.

## Remaining limitations

* CPU-only guest verification cannot prove driver/DLL behaviour on the user's
  Windows machine; the Check GPU dialog and the distinct error messages are the
  diagnostic path there.
* Word-level de-duplication needs `word_timestamps=True` (slower); it is enabled
  for the local capture path. Without words, segments are kept rather than
  guessed at.
* Recall remains an open measurement task for the user's actual audio.
