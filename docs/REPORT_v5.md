# audio-whisper v5 — noisy keyword/name detection (items 1–9)

Base LKG: `8f86553fed3e42a0ed46174fa27b4df1461afeba`.
This candidate implements all nine follow-up items. It keeps the existing GPU
setup/`compute_type` behaviour unchanged, keeps every pre-existing test, and
does **not** claim that noisy speech is "always" caught. Real model weights,
the user's GTX 1080 Ti, Zoom/loopback audio and real Groq/Google/Azure/Discord
calls are **NOT_LIVE_VERIFIED / NOT MEASURED**; the tests use explicit fakes.

Full-suite result on the delegated CPU-only guest:
`QT_QPA_PLATFORM=offscreen python3 -m pytest -q` → **333 passed, 1 skipped**
(exit 0). The skip is the real faster-whisper download test because
faster-whisper is not installed in the guest. No `except TypeError` transcribe
retry exists; the download progress callback now selects its arity with
`inspect.signature` instead of exception control flow. Tests write only to
`tmp_path`/scratch, not tracked files.

## Item 1 — model presets and licences (`audio_whisper/presets.py`)
* Zoom preset `Giọng nói / Zoom`: PhoWhisper-large CT2 on GPU; on CPU,
  PhoWhisper-medium when RAM ≥ 8 GB and PhoWhisper-small below that; VAD **on**.
* Music preset `Nhạc`: VietLyrics `whisper-{small,medium,large-v2}-vietnamese-lyrics-transcription`
  converted to CT2 via `ct2-transformers-converter`; VAD **off**. The
  `xyzDivergence/...` ids are used as requested; the verified HF card
  `kelvinbksoh/...` and its Apache-2.0 licence are recorded in `MODEL_CARDS`
  (`LICENCE_CHECK_DATE = 2026-12-11`).
* Original Whisper remains selectable (`whisper-original-turbo`,
  `whisper-original-large-v3`).
* Weights are never bundled: every non-CT2/convert card has
  `requires_in_app_download=True`. `download_model`/`install_preset_model`
  accept an injectable fetch and a threading.Event-like cancel token and emit
  byte progress; conversion is a second explicit step.
* Proving tests: `test_zoom_preset_model_by_device_and_ram`,
  `test_music_preset_and_original`, `test_licence_table`,
  `test_downloader_progress_cancel_conversion`.
* **NOT MEASURED / NOT_LIVE_VERIFIED**: real PhoWhisper/VietLyrics accuracy,
  conversion time and the user's GPU. No weights were downloaded in CI.

## Item 2 — noisy name/keyword matcher (`audio_whisper/matcher.py`)
* `KeywordSpec` adds aliases, configurable `partial_syllables` and
  `partial_mode` (last-2 first, then any adjacent 2). The default depends only
  on syllable count: any keyword with more than two syllables gets partial=2,
  whether typed `cao minh quốc thái` or `Cao Minh Quốc Thái`; an explicit
  per-keyword setting still overrides it.
* The GUI keyword box parses these specs with `parse_keyword_specs()`: one
  keyword per line (the comma/semicolon list still works), with `|` options
  such as `Cao Minh Quốc Thái | alias: anh Tèo; Thái | partial=2`.
  `partial=0` disables the default partial rule. Lines without `|` behave
  exactly as before. `keyword_texts()` returns canonical names and aliases
  only, so hotwords, raw highlighting and the matcher never see the option
  syntax. The box documents the syntax in its placeholder and tooltip.
* Short (≤2 syllable) keywords are strict: every aligned syllable must be an
  accent/tone variant or a listed confusable, so `co gai`/`cô gái`/`Co Gai`
  reject `co gi ca`, `cô gi ca`, `con gai` and `con gái` in any accent form.
  A different coda/rhyme in a longer phrase (for example `cuống` against
  `bóng`) caps the phrase at 0.79, so it can be grey but never `xác nhận`.
  Tone/diacritic variants (`thiêu văng bóng em`, `thieu vang bong em`) and
  `thiu vang bong em` / `tiếu vằng bóng đem` remain at least `có thể`.
* `phonetic_syllable_score`: equal = 1.0; tone-mark-only = 0.93; confusable
  onsets/rhymes (t/th/tr/ch, d/gi/r, s/x, n/ng/nh/l, ai/ay, -nh/-n, …) = 0.90
  for that part; unrelated syllables score far lower.
* `match_rows` returns the three levels `xác nhận` / `có thể` / `bỏ qua` with
  `sources` (`local`, plus weighted Groq/Google/Azure/plugin scores when
  supplied). The GUI Keyword table has Level and Sources columns.
* `feed_transcript` scans candidates down to the configured `grey low` floor
  (default 0.60) with the same scorer/rows that produce the levels, so a
  0.6..threshold hit becomes a `có thể` row and calls `_verify_grey_match`.
  Levels are computed **per occurrence** from that match's own similarity and
  its own per-source scores, not inherited from the keyword's best row; in
  `thiếu vắng bóng em rồi thiếu vắng cuống em` only the 1.0 occurrence is
  counted and the 0.79 one stays `có thể` (regression:
  `test_feed_transcript_level_is_per_occurrence_not_keyword_best`).
  `bỏ qua` rows are still shown with their score/sources but are preview-only:
  they do not increment bell/stats/CSV or Discord counts.
* Hotwords are passed to faster-whisper only when the switch is on;
  `sanitize_hotword_leakage` detects prompt leakage structurally: it removes an
  output only when it reproduces the full joined hotword list (two or more
  distinct hotwords), the prompt prefix plus that list, or two distinct
  hotwords joined by the list separator. A segment that is exactly one
  keyword/name is genuine speech and is kept, so it can still match at
  `xác nhận`.
* Proving tests: `test_matcher_partial_name_and_aliases`
  (`quốc tài`, `quốc thái`, `em cao mình`), `test_matcher_anti_false_and_tone`
  (`cô gái` rejects `có gì cả` and `con gái`; `thiếu vắng bóng em` accepts
  `thiêu văng bóng em`), `test_phonetic_confusables`,
  `test_three_levels_sources`, `test_hotwords_passed_and_no_leak`,
  `test_hotwords_keep_real_sentence`,
  `test_matcher_nodiac_negatives_all_accent_forms`,
  `test_matcher_lowercase_partial_default_depends_on_syllables`,
  `test_gui_keyword_syntax_alias_partial_and_plain`,
  `test_gui_keyword_syntax_hotwords_strip_options`,
  `test_grey_reachable_feed_possible_row_not_counted_but_verified`.
* **NOT MEASURED**: recall/precision on the user's real noisy Zoom/meeting
  audio. The anti-false-match/positive cases are measured on text strings.

## Item 3 — optional third-party STT (`audio_whisper/verify_stt.py`)
* Default `enabled=False`; audio is never sent without both a provider key and
  `consent=True`. Grey-zone trigger is configurable (`grey_low=0.6` .. match
  threshold); audio is cut −3 s/+3 s around the suspect position and padded to
  the 10 s provider minimum.
* Providers: Groq (`/openai/v1/audio/transcriptions`, `whisper-large-v3`),
  Google STT (vi-VN `speechContexts` phrase hints), Azure Speech (vi-VN
  `phraseList`), plus `register_provider` plugin registry. Failed/timed-out
  sources are excluded; fusion is a configurable weighted average; verdict is
  `xác nhận` when fused ≥ threshold.
* Persisted JSON `QuotaStore` counts seconds/day, seconds/month and
  requests/minute, stops at 90% of the documented free allowance by default and
  exposes a warning near the limit. Keys are masked in logs (`mask_key`) and
  never printed.
* Proving tests: `test_verify_default_off_consent_gate`,
  `test_verify_grey_zone_fusion_masked_and_quota`,
  `test_verify_quota_auto_stop_and_plugin`.
* **NOT_LIVE_VERIFIED**: no real provider call was made and no real key exists
  in the tests.

## Item 4 — Discord alerts (`audio_whisper/discord_notify.py`)
* Non-blocking `enqueue`; a worker thread sends per webhook with at most **5
  requests / 2 s**, honours `Retry-After` on HTTP 429, and coalesces nearby
  matches for the same keyword.
* Payload has keyword, sentence, Vietnam time (UTC+7), per-source scores and an
  optional WAV attachment within the 8 MB limit; `send_test()` is the test
  button hook. Webhook URLs/tokens are masked in logs.
* Proving tests: `test_discord_payload_time_sources_coalescing`,
  `test_discord_rate_limit_retry_after_masked`,
  `test_discord_wav_and_test_button`.
* **NOT_LIVE_VERIFIED**: no real Discord webhook was called.

## Item 5 — drop reasons and loops (`engines.py`, `capture_pipeline.py`)
* Every excluded window now carries `DropReason(rule, detail, no_speech_prob,
  avg_logprob, compression_ratio)`; rules include `no_speech_prob`,
  `avg_logprob`, `compression_ratio`, `loop`, `hallucination_rule`,
  `no_segments`. Raw lines show `[drop: …]` and the existing metrics.
* Loop rule: the same sentence ≥3 times **with** high compression and poor
  avg_logprob is labelled `loop`; `TranscriptMerger` keeps only the first
  identical loop segment (`post_filter_count` 1, later ones 0), so it is
  counted once. Genuine repetition with good confidence (the `bóng em` ×30
  case) is not labelled.
* Proving tests: `test_drop_reason_and_loop`, `test_raw_entry_shows_drop`,
  `test_loop_is_labelled_and_counted_once_in_merger`, plus the existing
  `bóng em` ×30 audit tests.
* Music-preset parameters are traced to the user's measurement (VAD removed
  chorus 136–154 s etc.) but the VietLyrics model's own WER/latency on this
  VM is **NOT MEASURED** because the model weights/conversion are unavailable
  in CI. No measured preset table is claimed.

## Item 6 — duplicated Transcript lines: root cause and fix (`gui.py`)
Root cause: in `ListeningWorker._apply_chunk` the same chunk text was emitted
twice — once on `transcript_ready` and again inside `chunk_ready` — and
`MainWindow` connected **both** signals (`transcript_ready` → `_append_transcript`
and `chunk_ready` → `_on_chunk_ready`, which also appends). Each chunk therefore
appended the line twice. The fix removes the `transcript_ready` emission on the
chunk path; `chunk_ready` is the single append path, while the non-chunk
`_transcribe` path still uses `transcript_ready`. Bell, stats, CSV and Discord
are fed from one `feed_transcript` per chunk, so their counts are not doubled.
Proving tests: `test_chunk_ready_appends_once` (asserts one append and that
`_apply_chunk` does not emit `transcript_ready`) and
`test_counts_not_doubled_for_bell_stats_table_discord` (one bell, one stats
row/table row, one Discord enqueue). Existing 30-occurrence/10-chunk tests stay
green.

## Item 7 — LocalAgreement-2 streaming (`audio_whisper/streaming.py`)
* Sliding buffer ≤ 30 s, update every 1.5 s (configurable), LocalAgreement-2
  common-prefix commit; tentative text is exposed for display but only
  committed text is matched/counted. `match_committed`/`match_tentative` make
  the separation explicit. The fixed-chunk mode remains available
  (`fixed_chunks`, `FixedChunkStreamer`; the existing capture path is retained).
* Proving tests: `test_local_agreement_buffer_cadence_no_double_count`,
  `test_streaming_thirty_genuine_repetitions_counted_once` (30/30 committed
  exactly once), `test_streaming_interval_and_fixed_mode`.
* **Post-trim alignment fix (identical/periodic tokens).** Root cause: after
  the sliding window trimmed, `_update()` chose the token shift purely by the
  longest common prefix over candidate shifts. For identical tokens shift 0
  always has the longest prefix, so `committed_index` stayed at the previous
  value, no new token was committed and the stream stalled (60 spoken
  `alert`s through a 30 s buffer committed only 30; the 30-slot 1 s-step probe
  committed 15). Fix: `_trim()` accumulates the dropped sample count and
  `_update()` computes an expected token shift from
  `dropped_samples / previous_buffer_samples` (plus a fractional carry, since
  the transcribe callable returns text only). Tail-consistent shifts (the
  previous hypothesis suffix exactly matches the new hypothesis) are ranked by
  closeness to that expected shift; the no-common-prefix fallback likewise
  picks the committed-overlap size closest to the expected index instead of
  the blindly largest one. Commits still only come from `committed_index`
  upward, so unique words are never duplicated. Proving tests:
  `test_sixty_identical_words_through_30s_buffer_commit_all`,
  `test_sixty_identical_words_with_injected_clock`,
  `test_thirty_tone_slots_commit_every_slot[1|2]`,
  `test_identical_word_matrix_commits_every_spoken_word` (buffer 10/30 s,
  25/60/95 words, cadence 1/2 s),
  `test_unique_words_commit_exactly_once_in_order`,
  `test_repeated_phrase_counts_every_repetition`,
  `test_committed_count_never_stalls_after_buffer_fills`, and the in-memory
  mutant `test_mutation_disabling_commit_slice_breaks_repetition_probe`.
  Measured on synthetic fake transcribers only; real-model streaming is
  **NOT_LIVE_VERIFIED**.
* **NOT MEASURED**: live latency on the user's GPU/Zoom audio.

## Item 8 — optional denoiser (`audio_whisper/denoise.py`)
* Default OFF; importing the module does not import `df`/`deepfilternet`;
  `load_denoiser(False)` returns `None` and `apply_denoise(enabled=False)` is a
  pass-through. DeepFilterNet is imported only inside the enabled path, and a
  fake denoiser is injectable.
* Proving tests: `test_denoise_off_no_import_and_fake_on`.
* A/B recall on the synthetic SNR set is **NOT MEASURED** here because the
  DeepFilterNet/torch wheels are unavailable in the guest; no benefit is
  claimed. Vocal separation was intentionally excluded, per the user's
  instruction.

## Item 9 — offline evaluation (`tools/eval_offline.py`)
* WER/CER, keyword recall and false positives over a model × preset × denoise ×
  STT grid. Synthetic samples are built from Vietnamese TTS (espeak-ng) mixed
  with pink cafe/street noise at SNR 10/5/0 dB; when TTS is unavailable the
  script uses a deterministic placeholder and writes `NOT MEASURED` for TTS.
  Mock providers exercise the text pipeline; real models/providers are
  `NOT MEASURED`. Outputs (`results.json`, `per_cell.csv`, `summary.md`) go to
  the given/temporary out directory, never to tracked files.
* Proving tests: `test_eval_metrics_and_mock_grid`, `test_eval_cli`.
* **NOT MEASURED**: real-model WER and real-provider accuracy.

## Wiring pass — GUI/pipeline runtime use and level gating

This follow-up wires the v5 modules into the running app (they existed but were
not called) and adds the audit probes as permanent tests:

* **Third-party STT**: `MainWindow.feed_transcript` calls
  `verify_stt.ThirdPartyVerifier` only for a `có thể` match, only when the
  default-OFF consent checkbox is ticked and at least one provider is enabled
  with a key. The GUI has consent + privacy warning, masked Groq/Google/Azure
  key fields (Azure region), grey/possible/confirm thresholds, per-source
  weights and quota caps; `QuotaStore` is created at startup from
  `default_quota_path()` and persists counters. The fused verdict and
  per-source scores (including `name (failed)` for excluded providers) update
  the Keyword table. `verify_stt` now logs provider failures with the key and
  URL query secrets redacted instead of swallowing the secondary matcher error.
* **Streaming**: the Settings tab offers `Fixed chunks (default)` and
  `Streaming LocalAgreement-2 (<=30 s buffer, 1.5 s update)`.
  `ListeningWorker._run_streaming_session` drives the new
  `capture_pipeline.StreamingCapturePipeline` (which uses
  `LocalAgreementStreamer`), commits agreed text once, and emits tentative text
  only to a display label. A 30× `bóng em` stream through the pipeline yields
  exactly 30 stats rows/bells, not 60.
* **Denoise**: the default-OFF toggle sets `ListeningWorker.denoise_enabled`;
  `audio_whisper.denoise` is imported lazily and `load_denoiser`/`apply_denoise`
  run before ASR. A subprocess test proves the module is absent from
  `sys.modules` when off; a fake denoiser proves the ON path feeds zeroed audio
  to the transcriber.
* **Discord**: Settings has 1..n webhook URLs in a masked preview, optional
  `có thể` sending, optional WAV attach, **Apply webhooks** and **Gửi thử**.
  Startup and every change call `set_discord_webhooks` (definition + one call
  site = the `w2.py` settings probe). The rate-window mutation probe asserts a
  6th send sleeps >= 1.9 s, so disabling the 5 req / 2 s window fails the test.
* **Level gating**: `feed_transcript` records/rings/enqueues only for
  `xác nhận`; `có thể` only when the "send/alert `có thể`" switch is on; `bỏ
  qua` is added to the table via `StatsTracker.preview` (no count, no CSV, no
  bell, no Discord). Regression tests drive these levels through the real
  matcher and `feed_transcript`.
* **models.py**: the `except (TypeError,)` progress-arity retry was replaced by
  `inspect.signature` arity selection (test: one- and two-argument callbacks);
  no exception retry remains around `transcribe`.
* **Probes**: `tests/test_mission_d_wiring.py` permanently contains a non-git
  equivalent of `.agentos_audit/wire.py` (every v5 symbol is used outside its
  own module) and the `w2.py` settings check (verify/streaming/denoise refs and
  `set_discord_webhooks` call sites), plus the seven runtime regressions above.
  The controller's `wire.py` itself shells out to `git grep`; in this source-only
  tree there is no `.git`, so its "not a git repository" output is an
  infrastructure issue, not a missing runtime call.
* **NOT MEASURED / NOT_LIVE_VERIFIED**: real provider responses, real Discord
  delivery, real DeepFilterNet A/B and live Zoom latency still require the
  user's hardware and keys. The verified evidence here is the offscreen GUI /
  pipeline behaviour with fakes that mirror the real signatures.

## Honest status summary
| Item | Implemented | Proving test | Measurement |
|---|---|---|---|
| 1 presets | yes | preset/licence/download tests | NOT MEASURED (weights/GPU) |
| 2 matcher | yes | partial/anti-false/tone/hotword tests | text-level measured; noisy audio NOT MEASURED |
| 3 STT verify | yes | consent/grey-zone/quota/plugin tests | NOT_LIVE_VERIFIED |
| 4 Discord | yes | queue/rate/Retry-After/coalesce/wav tests | NOT_LIVE_VERIFIED |
| 5 drop/loop | yes | drop-reason/loop tests | Music params traced; model WER NOT MEASURED |
| 6 double lines | yes (root cause fixed) | single-append/no-double-count tests | measured in offscreen GUI |
| 7 LA2 streaming | yes | buffer/commit/30-repetition tests | live latency NOT MEASURED |
| 8 denoise | yes (default OFF) | lazy-import/fake tests | A/B NOT MEASURED |
| 9 eval | yes | mock grid/CLI tests | real model/provider NOT MEASURED |
| wiring + level gating | yes | `tests/test_mission_d_wiring.py` (14 tests, real GUI/pipeline, signature-exact provider/denoiser fakes) | offscreen GUI measured; live providers/Discord/hardware NOT_LIVE_VERIFIED |

Every item 1–8 is implemented. No silent `except TypeError` retry
exists on the transcribe path. The candidate is experimental until the
controller's independent verification and is not claimed as LKG.

## Audit regression fixes (job_ec4892b90488)
* Hotwords passed **per call** through `TranscribeParams` are now read from the
  same kwargs sent to `model.transcribe` and sanitised for every segment
  (`engines.py`, `LocalEngine.transcribe`); the fix no longer depends on the
  engine-level `use_hotwords` flag. Real speech in the same segment survives.
* `DiscordNotifier.send_test(webhook)` carries its explicit target on the queued
  item, so `process_pending`/the worker posts exactly once to that URL;
  `send_test(None)` still targets every configured webhook. Webhook URLs remain
  masked in logs.
* Silent exception handlers in the touched files now log at warning/debug.
* Proving tests: `tests/test_audit_regressions.py` (signature-exact
  faster-whisper and `requests.post` fakes; measured on the guest).
  Real faster-whisper models, Discord and provider APIs remain
  **NOT_LIVE_VERIFIED / NOT MEASURED**.
