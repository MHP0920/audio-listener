# audio-whisper v4 — core fixes (L1–L7, C10/C11/C14/C16)

Base: LKG `ed3f4b401fc46d7b7279ffbf628747d904c9ed3d` (`aw4`).
This job implements the **core** follow-up only. C8 (preset measurement), C9
(streaming), C15 (denoise) and C12 (diarization feasibility) are **NOT
IMPLEMENTED / NOT MEASURED** in this candidate; their honest status is stated
in the last section. The GPU setup, `compute_type` selection and NVIDIA
library loading behaviour in `gpu_setup.py` are unchanged;
`TranscriptMerger._is_duplicate` is unchanged.

The occurrence-count follow-up changes only `matcher.py` (every non-overlapping
occurrence of a keyword is returned), `gui.py` (`feed_transcript` records one
row/detection per occurrence and keeps the exact span), the new
`tests/test_v4_fixes.py` cases, `scripts/gui_screenshots.py`, and this report.

## Fix ↔ proving test

| Bug | Fix (files) | Proving test(s) in `tests/test_v4_fixes.py` |
|---|---|---|
| L1 / C1 — GUI params never reach the model | One `TranscribeParams` path: `LocalEngine.transcribe(audio, params=...)`; `_transcribe_kwargs` forwards only supported local keys incl. `vad_filter`, `no_speech_threshold`, `log_prob_threshold`, `compression_ratio_threshold`, `temperature`, `beam_size`, `word_timestamps`, `language`; no `except TypeError` re-call; `LocalEngine(vad_filter=False)` default | `test_params_fake_model_records_gui_values`, `test_params_gui_worker_infer_chunk_reaches_real_model`, `test_params_no_typeerror_recall_fallback` |
| L1b / C1 — API engines reject GUI params | `GroqEngine.transcribe` / `OpenAICompatEngine.transcribe` accept `params=`; only language/prompt/model are sent, other keys are dropped and logged once | `test_params_api_engines_accept_transcribe_params` |
| L2 / C2 — hallucination filter deletes repeated speech | `filter_segments` now only labels (`hallucination_reason`), never deletes; repetition alone is not a criterion (needs low confidence); Raw transcript carries the label and raw/post-filter counts; phrase `cảm ơn các bạn đã theo dõi` added | `test_raw_bong_em_thirty_times_kept_and_counted`, `test_hallucination_labels_without_deleting_segments`, `test_raw_ten_identical_chunks_all_shown_and_matched`, `test_hallucination_repetition_requires_low_confidence` |
| L3 / C3 — prompt leak | No keyword-bearing `initial_prompt` by default; hotwords only when the switch is on and the installed library supports them; GUI switch off by default | `test_prompt_no_keyword_leak_and_hotwords_off_by_default`, `test_prompt_hotwords_optional_switch` |
| L4 / C4 — character-ratio keyword mismatch | `matcher.py` rewritten: syllable decomposition (onset/rhyme/tone), equal-length sliding windows across chunk boundaries, per-syllable scores, stricter single-syllable threshold, exact character span returned for highlighting. Per-syllable score compares the tone-stripped syllable at character level, so a one-character typo (`cấpp` vs `cấp`) stays above 0.80 while `cô`/`con` stays below; accent-only differences score 1.0 (v3 accent-insensitive behaviour) | `test_matcher_syllable_rejects_correct_lookalikes`, `test_matcher_syllable_accepts_tone_and_diacritic_variants`, `test_matcher_threshold_95_rejects_old_0923_case`, `test_matcher_span_across_chunk_boundaries`, `test_matcher_single_syllable_is_stricter`, `test_near_miss_above_threshold_matches`, `test_feed_transcript_matches_stats_charts_and_screenshot` |
| C4 follow-up — only one occurrence returned | `KeywordMatcher.find_matches` scores every equal-length syllable window and greedily keeps every non-overlapping occurrence; `gui.feed_transcript` records one detection/table row per occurrence (exact span kept) instead of one best match per keyword | `test_matcher_returns_every_non_overlapping_occurrence`, `test_gui_counts_every_occurrence_in_one_segment`, `test_gui_counts_every_occurrence_across_ten_chunks` |
| L5 / C5 — fixed `temperature=0.0` | `TranscribeParams.temperature` default `(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)`; GUI comma list parsed and forwarded | `test_temperature_default_fallback_and_gui_parse`, `test_temperature_values_reach_model` |
| L6 / C6 — hard-coded `GPU / CUDA (float16)` label | `DEVICE_CHOICES` no longer hard-codes float16; `transcriber.device_label()` builds `GPU / CUDA (<chosen compute type>)`; GUI labels from the selected compute type | `test_label_comes_from_compute_type_not_hard_coded_float16` |
| L7 / C7 — GUI cut off | Settings inside `QScrollArea`; `Advanced settings` group collapsible and collapsed by default; Transcript/Raw/Matches in `QSplitter`; offscreen 1366×768 and 1920×1080 checks + screenshots to `$AGENTOS_EVIDENCE` | `test_layout_scroll_advanced_splitter_1366_and_1920` |
| C10 — evidence audio | `EvidenceRecorder` keeps a rolling buffer and saves a −3 s…+3 s WAV per match, rotating by count/size; the history window is sized from the whole chunk plus 3 s pre-roll, 3 s post-roll and a 2 s margin (bounded to 600 s), so a match at 5/15/27 s inside a 30 s chunk keeps the correct samples; evidence-save failures are logged with `logger.exception` and shown in the GUI status bar instead of being swallowed; Keyword table has Play selected / Open evidence folder controls plus an Evidence column | `test_evidence_recorder_saves_minus3_plus3_wav_and_rotates`, `test_evidence_and_play_buttons_save_match_clip`, `test_evidence_long_chunk_match_saves_correct_span[5s/15s/27s]`, `test_evidence_failure_logged_and_visible` |
| C16 — raw-audio default folder | `default_raw_audio_dir()` chooses `%LOCALAPPDATA%\audio-whisper\raw-audio` on win32 and `~/.local/share/audio-whisper/raw-audio` otherwise; GUI shows the path, has Open folder, and disables it when nothing is written | `test_rawdir_default_per_platform_and_gui_toggle` |
| C11 — watchdog | `ListeningWorker` raises `WorkerWatchdogError` after N×chunk seconds without audio, emits a clear error and restarts capture (bounded retries); the worker imports `time` so the watchdog/timing paths cannot fail with `NameError`; no swallowed exceptions | `test_watchdog_silent_source_errors_and_restarts` |
| C14 — latency instrumentation | `ChunkTiming` records last-sample-captured, enqueued, transcribe start/end and shown times; GUI shows per-chunk latency; “running behind” includes the in-progress chunk and fill wait | `test_latency_behind_includes_fill_and_in_progress`, `test_behind_counts_in_progress_and_fill` |

## Fake audit

The v3 suite missed L1 because fakes accepted `**kwargs` or a narrow
`transcribe(self, samples)` and the production code silently retried without
parameters. Fixed/audited fakes now mirror real signatures:

* `tests/test_engines_v2.py::FakeWhisperModel.transcribe` — explicit
  faster-whisper parameter list (no `**kwargs`); a wrong keyword raises.
* `tests/test_gui_v2.py::FakeTranscriber`, `WorkerTranscriber` — accept
  `params=` like the real engines.
* `tests/test_gui_autoselect.py::FakeTranscriber` — same.
* `tests/test_regression_v11.py::FakeTranscriber` — same.
* `tests/test_capture_pipeline.py::SlowModel` / `FlakyModel` — accept
  `params=` (no permissive `**kwargs`).
* `tests/test_transcriber.py` model fakes — explicit `language`/`vad_filter`/
  `beam_size` arguments instead of `**kwargs`.
* New `tests/test_v4_fixes.py::RecordingModel.transcribe` uses the real
  faster-whisper signature and records every forwarded keyword.

Two v3 assertions encoded the old bug and were corrected with the behaviour:
`LocalEngine` no longer defaults `vad_filter=True`, and it no longer builds an
implicit keyword prompt; repetition alone no longer counts as a hallucination.

## Changed files

The core v4 candidate changed `audio_whisper/matcher.py`,
`audio_whisper/capture_pipeline.py`, `audio_whisper/engines.py`,
`audio_whisper/gui.py`, `audio_whisper/transcriber.py`,
`audio_whisper/stats.py`, `tests/test_v4_fixes.py`, plus fake-signature fixes
in the existing tests. This occurrence-count follow-up changes exactly:
`audio_whisper/matcher.py`, `audio_whisper/gui.py`,
`tests/test_v4_fixes.py`, `scripts/gui_screenshots.py` and this report.
The audit repairs A–D on top of `26f37865` change exactly:
`audio_whisper/engines.py` (A), `audio_whisper/audio_capture.py` +
`audio_whisper/gui.py` (B), `audio_whisper/transcriber.py` (C),
`scripts/gui_screenshots.py` + this report (D), add
`tests/test_v4_audit_fixes.py` and correct two stale assertions in
`tests/test_gui_v2.py` to the new B contract. The `a5fb4075` repair pass also
touches `audio_whisper/models.py` and `audio_whisper/app.py` (only to make the
two unrelated TypeError handlers explicit, `# not a transcribe fallback`) and
updates `scripts/gui_screenshots.py` / `tests/test_v4_audit_fixes.py` for the
same-file screenshot case and the D repeat-count tests.
`gpu_setup.py` and `TranscriptMerger._is_duplicate` are untouched.

## Audit repairs A–D (scope-corrected continuation of 26f37865)

Repairs applied on the exact parent candidate `26f37865`:

* **A — hallucination label needs compression AND low log-prob.**
  `engines.hallucination_reason` flagged `low_confidence` from
  `compression_ratio > 2.4` *alone* (or `no_speech_prob` alone), so real
  repeated singing ("bóng em" ×30, ratio ≈ 3.0, `avg_logprob` −0.3) was
  labelled and excluded from the local transcript/matching (0 of 30). The
  confidence gate now requires **both** a high compression ratio **and**
  `avg_logprob < −1.0`; labelled segments were already never deleted and stay
  visible in Raw. Proving tests: `tests/test_v4_audit_fixes.py`
  `test_A_bong_em_x30_ratio3_logprob_m03_not_labelled`,
  `test_A_gui_feed_transcript_counts_30`,
  `test_A_repetition_still_labelled_with_low_logprob`.
* **B — capture-path errors are never swallowed.** The flagged
  `audio_capture.py` handlers, each listed as on-path or not:

  | audio_capture.py line | handler | On capture path? | Treatment |
  |---|---|---|---|
  | ~123 | `_windows_devices` per-device name read | **No** — device *listing* | stays, debug log + comment |
  | ~255 | `ParecCapture.close` | **No** — best-effort cleanup | stays, debug log + comment |
  | ~325 | `SoundDeviceCapture.close` | **No** — best-effort cleanup | stays, debug log + comment |
  | ~395 | `SoundCardCapture.close` | **No** — best-effort cleanup | stays, debug log + comment |

  The actual capture path never swallows: every `read()` raises an explicit
  `RuntimeError` ("parec exited unexpectedly…", "Capture stream is closed",
  "WASAPI read failed: …"). `gui.ListeningWorker` now logs the capture error
  **once per distinct error**, reports it on the worker `error` signal and
  restarts the capture session through the C11 restart loop via the new
  `CaptureRestartError` (bounded by `max_restarts`); an open failure remains an
  explicit, non-restartable error. Proving tests:
  `test_B_wasapi_read_raises_logged_reported_and_restarted`,
  `test_B_pump_read_failure_logged_reported_and_restarted`,
  `test_B_wasapi_open_failure_is_explicit`,
  `test_B_open_failure_reports_error_without_restart`,
  `test_B_cleanup_close_failure_is_debug_logged_only`. Two existing
  `tests/test_gui_v2.py` assertions encoded the old swallow-and-stop behaviour
  (`errors == ["end of test capture"]` with no restart) and were corrected to
  the new contract: the read error is reported **and** the session restarts
  (`worker.restarts >= 1`), keeping their original state-machine purpose.
* **B2 — remaining `except TypeError` audit (guidance item).** The only two
  remaining TypeError handlers are **not** transcribe-parameter fallbacks and
  were kept, now written as `except (TypeError,)` with an inline
  `# not a transcribe fallback` comment:
  `models.py _emit` (~707) adapts the download **progress-callback arity**
  (`progress(done, total)` → `progress(done)` for older callers), and
  `app.py stop_listening` (~102) tolerates Qt `disconnect()` raising
  `TypeError` when no slots are connected. Neither is on the transcribe path;
  the transcribe path has a single `TranscribeParams` path with zero
  call-again-without-params fallbacks. The source guard in
  `tests/test_v4_fixes.py` deliberately targets only the transcribe call paths
  (`gui.py`, `engines.py`, `capture_pipeline.py`, `transcriber.py`); it does not
  flag these two unrelated handlers.
* **C — CUDA label from real gpu_setup detection.** `transcriber.device_label`
  no longer guesses `gpu_setup.PROFILE_MODERN` (removed from
  `transcriber.py`): when the compute type is unknown it detects the real card
  for `device_index` via `gpu_setup.detect_gpus()`, classifies the profile and
  calls `choose_compute_type` — Maxwell/Pascal → `int8_float32`, Volta/Turing/
  Ampere → `int8_float16`, no GPU or failed `nvidia-smi` → `CPU (int8)`. GPU
  behaviour in `gpu_setup.py` is unchanged. Proving tests:
  `test_C_label_matrix_over_detected_gpu_profiles`,
  `test_C_no_gpu_and_smi_failure_give_cpu_label`,
  `test_C_transcriber_source_has_no_profile_modern`,
  `test_C_gui_combo_label_uses_detected_profile`,
  `test_C_explicit_compute_type_still_wins`.
* **D — screenshots + repeat-count + citations.** `scripts/gui_screenshots.py`
  writes screenshots for both 1366×768 and 1920×1080, with the advanced pane
  collapsed/expanded and the settings scrolled top/bottom, to
  `$AGENTOS_EVIDENCE` (or `./screenshots` when unset) and exits non-zero if any
  expected PNG is missing; when `OUTPUT_DIR` is already the evidence directory
  the script detects the same file (`os.path.samefile`) and skips the copy
  instead of raising `SameFileError`. The repeat-count audit was re-verified on
  this candidate with the real `KeywordMatcher` and the real
  `MainWindow.feed_transcript`: `bóng em` repeated 30 times in one text gives 30
  matches and 30 counted detections
  (`test_D_find_matches_returns_every_occurrence`,
  `test_D_gui_feed_transcript_counts_30_occurrences`), and 10 identical
  consecutive chunks give 10 matches
  (`test_D_ten_identical_chunks_each_produce_one_match`). No matcher code was
  changed, and the `cô gái` vs `có gì cả` / `con gái` rejections plus the
  tone-tolerance case still pass. Citations added below for C9, C15 and the
  C12 loopback limit. C9/C15 remain NOT IMPLEMENTED and C8 remains
  NOT MEASURED (dry-run only).

## Screenshots

`scripts/gui_screenshots.py [OUTPUT_DIR]` builds the real `MainWindow` with
`QT_QPA_PLATFORM=offscreen` (stub transcriber/alerter only). It writes, for
each of 1366×768 and 1920×1080, the advanced settings group collapsed and
expanded with the settings pane scrolled to the top and to the bottom:
`gui_<W>x<H>.png`, `gui_<W>x<H>_bottom.png`, `gui_<W>x<H>_advanced.png` and
`gui_<W>x<H>_advanced_bottom.png`. The destination is `OUTPUT_DIR` when given,
else `$AGENTOS_EVIDENCE`, else `./screenshots`; the script exits non-zero if
any expected PNG is missing. The PNGs are evidence artifacts and are not
tracked in the repository.

## Verification status

* This pass ran the full suite on the delegated CPU-only VM with unmasked exit
  codes (`QT_QPA_PLATFORM=offscreen python3 -m pytest -q`): **273 passed,
  1 skipped, exit 0**. The skip is the real `faster-whisper` model-download
  test because the library is not installed in the VM. Running
  `scripts/gui_screenshots.py` with no argument while
  `$AGENTOS_EVIDENCE` is set (or with that directory as `OUTPUT_DIR`) exits 0
  and leaves the eight PNGs in place. The candidate is still experimental until
  the controller's independent verification; no LKG promotion is claimed.
* **NOT_LIVE_VERIFIED**: Windows 10/11, GTX 1080 Ti, `large-v3-turbo`,
  Vietnamese songs, Zoom/loopback capture. GPU behaviour is retained but this
  job ran on the CPU-only VM.
* The rejection tests use the 95% threshold (they set
  `threshold_spin`/`KeywordMatcher` to 95) — that is the threshold at which
  the C4 rejection cases are evaluated; the GUI/matcher default remains
  `DEFAULT_THRESHOLD = 0.80` from the LKG. The C10 history fix is covered by
  `test_evidence_long_chunk_match_saves_correct_span[5s/15s/27s]` and
  `test_evidence_failure_logged_and_visible`.

## C8 / C9 / C12 / C15 status (honest)

* **C8 preset measurement — NOT MEASURED.** Only `scripts/measure_presets.py
  --dry-run` with a fake model/cell grid was exercised. No real audio, no
  `faster-whisper` model download and no GTX 1080 Ti run was performed, so no
  measured WER/latency table is claimed.
* **C9 streaming — NOT IMPLEMENTED.** The existing fixed-chunk capture path is
  retained. A LocalAgreement-2 streamer was evaluated on paper only:
  `ufal/whisper_streaming` describes itself as outdated in 2025 and superseded
  by SimulStreaming (torch-only); WhisperLiveKit is a WebSocket server with
  heavy optional dependencies. Neither is integrated here, and streaming
  latency on the user's GPU is **NOT MEASURED**.
  Sources: ufal/whisper_streaming — https://github.com/ufal/whisper_streaming ;
  SimulStreaming — https://github.com/ufal/SimulStreaming ;
  WhisperLiveKit — https://github.com/Quantmetic/WhisperLiveKit .
* **C15 denoise — NOT IMPLEMENTED.** No `noisereduce` integration or denoise
  toggle is present in this candidate.
  Sources: noisereduce — https://github.com/timsainb/noisereduce ;
  RNNoise (recurrent noise suppression) — https://github.com/xiph/rnnoise ;
  Demucs (music/voice separation) — https://github.com/facebookresearch/demucs .
* **C12 diarization — NOT IMPLEMENTED.** Only feasibility context was
  considered (separate speaker-embedding/diarization dependency, not part of
  this fix); no diarization code or accuracy measurement exists.
  Loopback limit: WASAPI loopback records the **whole system mix** — all
  applications/speakers are already mixed into one stereo stream, so per-line
  speaker attribution (diarization) cannot be recovered from the loopback
  capture alone; it would need per-app/per-session taps or a microphone
  source. Source: Microsoft Core Audio, Loopback recording —
  https://learn.microsoft.com/en-us/windows/win32/coreaudio/loopback-recording .
* No claim is made that noisy speech is “always” caught or that false matches
  are eliminated; the matcher and labels are conservative by design.
