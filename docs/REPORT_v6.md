# audio-whisper v6 — Mission E report (items 1–9)

Base LKG: `723ca734c809e9d2724f9fe8023de42923e81e42` (Mission D).
This candidate implements the Mission E deliverables at the repository root.
It keeps the existing GPU setup behaviour (`audio_whisper/gpu_setup.py` and
`tests/test_gpu_setup.py` byte-identical to the base), keeps every Mission D
default behaviour unless a measured HELD-OUT result says otherwise, and keeps
all pre-existing tests green.  Windows, GPU/CUDA, Zoom/loopback hardware, real
Discord webhooks and real third-party STT providers remain
**NOT_LIVE_VERIFIED / NOT MEASURED**; no real keys, webhooks or spending were
used.  **No claim is made that noisy speech is "always" caught** — the
measured numbers below are small and model-limited, and confidence intervals
are reported.

## Measured environment

- Guest VM `vm_5096d0d6eeef` (CPU only), Python 3.13.5 in a scratch venv with
  faster-whisper 1.2.1 / ctranslate2 4.9.3; model: cached
  `Systran/faster-whisper-tiny` CTranslate2 snapshot (MIT), CPU int8, 8 threads.
- Real speech: read-only VIVOS cache (CC BY-NC-SA 4.0; cached subset 1580 wavs).
  The cached VIVOS subset plus multi-voice espeak-ng TTS fallback covers target
  names; manifests report `real_speech=true` and `tts_fallback=true`.
- Data/noise/RIR/codec/SNR matrix, hard negatives, licences and research URL
  probes are documented in `eval/mission_e/README.md`.  Generated audio,
  manifests and ASR cache stayed in `$AGENTOS_SCRATCH` (never tracked).
- Note on decode settings: on CPU the cached tiny model with faster-whisper's
  default temperature fallback took up to ~15 s/clip on noisy clips, so the
  evaluation uses deterministic `temperature=0.0`,
  `condition_on_previous_text=False`, `no_repeat_ngram_size=3`, `vad_filter=True`;
  baseline = beam 5, second hypothesis = greedy beam 1.  This is a CPU-time
  constraint for the comparative measurement, not a claim about the user's
  GPU/turbo model.

## Item 1 — new evaluation set

- Deterministic seeded generator `eval/mission_e/generate_dataset.py`
  (default seed `20261217`).
- Clean speech: VIVOS real utterances + multi-voice/speed espeak-ng TTS fallback
  (labelled TTS fallback, not real human speech).  Babble (other VIVOS/TTS
  utterances) + synthetic keyboard clicks + room noise; seeded synthetic RIR
  (RT60 0.35 s, early reflections); FFmpeg libopus 16 kbit/s Zoom-like
  round-trip with seeded 3% 20 ms packet loss and AGC; SNRs 10/5/0/−5 dB.
- Targets (7): `Cao Minh Quốc Thái`, `Nguyễn Văn An`, `Trần Thị Bích Ngọc`,
  `Hà Nội` (names/place), `thiếu vắng bóng em`, `đường phố`, `cô gái`.
- Hard negatives: `có gì cả`, `con gái`, `chả có gì hết`, `cô con gái nhỏ`,
  similar names `Lê Văn Bình` / `Phạm Thị Lan`, hallucination phrases
  `hãy subscribe cho kênh` / `đừng quên subscribe kênh này`, music tones,
  silence, real VIVOS non-target speech; positive tone variant
  `thiêu văng bóng em` for `thiếu vắng bóng em`.
- TUNE/HELD-OUT: speaker-disjoint VIVOS split + disjoint TTS texts/voices;
  test asserts zero sample-id / wav-sha / clean-sha overlap and deterministic
  manifest sha256.  Counts: TUNE 64 clips (32 positive / 32 hard-negative,
  16 per SNR), HELD-OUT 68 clips (36 positive / 32 hard-negative, 17 per SNR).
- Licences/research probes (details in `eval/mission_e/README.md`):
  VIVOS CC BY-NC-SA 4.0 (read-only, not redistributed); PhoWhisper tags
  `license:bsd-3-clause` (API `license` field None, gated auto) -> not bundled,
  in-app download only; PhoASR `Qualcomm-AI-Research/PhoASR-whisper-small`
  cardData `bsd-3-clause-clear` + `other` /
  `qualcomm-responsible-ai-license` (extra terms) -> not bundled, download
  only; VietLyrics Apache-2.0 (not bundled); Systran tiny MIT (cached, not
  bundled); CB-Whisper arXiv `2402.16602` probe returned an unrelated GNER
  paper -> unverified, **probe failed, unverified -> not bundled**; Common
  Voice vi not downloaded/not used (explicit).  espeak-ng GPL-3.0 and FFmpeg
  libopus build-time only.

## Item 2 — multi-hypothesis matching with learned costs

- New `audio_whisper/multihyp.py`: confusion-network fusion over 2–3
  hypotheses (supports 2–3 transcribers/decodes, weights, partial rules,
  learned costs, uniform fallback only when the costs file is missing).
- `learn_confusion_costs()` learns onset/rhyme/tone substitution costs from
  TUNE reference/ASR pairs (no hand-written confusion table); the measured run
  wrote `eval/mission_e/results/learned_costs.json` from 51 TUNE pairs,
  297 substitutions (onset 278 / rhyme 256 / tone 195 learned counts), loaded
  at runtime.
- Mission D anti-false-match tests stay green; the new matcher also rejects
  `có gì cả` / `con gái` for `cô gái` and accepts `thiêu văng bóng em` for
  `thiếu vắng bóng em` (including when learned costs are loaded).
- Comparator (1 hypothesis baseline vs 2-hypothesis fusion: tiny beam5 +
  tiny greedy, threshold 0.80):

| Split | Method | Recall | Recall 95% CI | FP/hour | FP/hour 95% CI |
|---|---|---:|---|---:|---|
| TUNE | Baseline D | 0.000000 | [0.0, 0.0] | 0.000000 | [0.0, 0.0] |
| TUNE | Multi-hyp + learned costs | 0.062500 | [0.0, 0.153906] | 20.883269 | [0.0, 66.584901] |
| HELD-OUT | Baseline D | 0.055556 | [0.0, 0.133378] | 0.000000 | [0.0, 0.0] |
| HELD-OUT | Multi-hyp + learned costs | 0.083333 | [0.0, 0.181878] | 0.000000 | [0.0, 0.0] |

Per-SNR held-out recall (10/5/0/−5 dB): baseline 0.222222 / 0 / 0 / 0;
multi-hyp 0.222222 / 0.111111 / 0 / 0.  Per target only `cô gái` is detected
(baseline 2/8, multi-hyp 3/8); all other targets 0 with tiny model.
`defaults_decision`: multi-hyp has a point-estimate held-out recall of 3/36 vs
2/36 at the same 0 FP/hour, but the paired clip-level bootstrap 95% CI of the
recall gain is **[0.0, 0.0909]** with **lower bound 0.0** (68 paired clips,
seed 20261318; the advantage is one clip). Because the
lower bound is not strictly > 0, `feature_flags.py` keeps
`multihyp_learned` **OFF** and `baseline_vs_new.json` records
`enabled_by_default=false`, `flag="OFF"` (`new_default_method="baseline_D"`).
The runtime loads the learned TUNE costs and consumes the flag: if a future
measured run sets it ON, `MissionERuntime.build_matcher()` builds the
`MultiHypothesisMatcher` with those costs. Mission D defaults are unchanged.

## Item 3 — CPU acoustic KWS

- New `audio_whisper/acoustic_kws.py`: CPU-only, text-independent
  keyword-vs-filler acoustic score using Whisper-encoder mean-pooled embeddings
  (CB-Whisper-style idea; lazy import, injectable embedder, no transcript
  used).  Templates were built from TUNE clean keyword/filler audio; threshold
  selected on TUNE, held-out untouched.
- **MEASURED (CPU Whisper-encoder embeddings)** on the same set:
  TUNE recall 0.031250 (1 TP / 0 FP, CI [0, 0.1], 0 FP/hour); HELD-OUT
  0.000000 recall (0 TP), 1 FP = 22.561367 FP/hour (CI [0, 71.884702]),
  recall at baseline held-out FP/hour (0.0) = 0.0.
- Does not beat baseline -> **OFF** (`defaults_decision.acoustic_kws.flag=OFF`).

## Item 4 — auto alias/template generation

- New `audio_whisper/aliases.py`: multi-voice/speed espeak-ng TTS -> noisy ASR
  -> mis-hearing candidates -> greedy TUNE filter that keeps only aliases not
  raising TUNE FP -> HELD-OUT confirmation (held-out FP must not rise).
- `eval/mission_e/results/alias_generation.json`: MEASURED (espeak-ng TTS),
  4 variants x 7 targets; 1 candidate (`Hà Nội` -> `hả, nhồn.`) kept on TUNE
  and confirmed on HELD-OUT with FP/h 0->0; no other target produced kept
  aliases.  Alias-boosted matcher held-out recall 0.055556 (same as baseline,
  CIs [0, 0.133378], 0 FP/hour) -> **OFF**.

## Item 5 — calibration

- New `audio_whisper/calibration.py`: Platt + isotonic calibrators fit on TUNE
  only, per-level thresholds by target precision for `xác nhận` / `có thể` /
  `bỏ qua`, PR points with FP/hour, unit tests on synthetic scores.
- Measured TUNE fit: isotonic calibrator, target precision 0.95 (xác nhận) and
  0.80 (có thể) both select probability threshold 1.0; held-out confirmed:
  3 TP / 0 FP, precision 1.0, recall 0.083333, FP/hour 0.0; levels: bỏ qua 473,
  có thể 0, xác nhận 3.  Held-out recall 0.083333 (CI [0, 0.181878]), FP/hour
  0.0 (CI [0, 0.0]); held-out PR curve (9 sampled points) in
  `results/baseline_vs_new.json`.  The point estimate is 3/36 vs 2/36
  (0 FP/hour) but the paired clip-level bootstrap 95% CI of the recall gain
  is [0.0, 0.0909] with **lower bound 0.0** (one clip), so the policy keeps
  calibration **OFF**
  behind a flag in `feature_flags.py` and `baseline_vs_new.json`; Mission D
  thresholds/defaults are unchanged.  The runtime loads the persisted
  calibrator artifact (identity/default fallback documented when absent) and
  consumes the flag: if a future run sets `calibration` ON, score-to-level
  classification uses the calibrated probabilities and per-level thresholds.
  Calibration itself does not change the ONNX/GPU setup or provider defaults.

## Item 6 — user feedback

- New `audio_whisper/feedback.py`: injectable SQLite store (tmp_path in tests,
  local user path in app), correct/incorrect feedback rows, per-name threshold
  auto-adjust (incorrect raises, correct lowers, clamped [0.55, 0.99]),
  alias proposal/approve/reject/review queue, `spec_with_feedback()`, JSON
  export.  Tests: `test_feedback_store_thresholds_persist_and_alias_review`.
  Local-only; no telemetry/network.  The real GUI matches table now has a
  **Correct** / **Incorrect** button pair on every row wired to
  `runtime.record_feedback` (per-name threshold applied on the next match);
  a Correct click on a non-exact matched span proposes an alias, and the
  **Approve alias…** dialog lists pending candidates for approve/reject.
  Covered by an offscreen Qt regression test using a tmp SQLite store.

## Item 7 — cascade

- New `audio_whisper/cascade.py`: light model first; heavy model and optional
  third-party verifier are called **only** in the grey zone
  `[grey_low, grey_high)`; returns stages, RTF, RSS and end-to-end latency.
  Tests prove high/low scores never escalate and grey escalates (with a fake
  verifier mirroring the real `ThirdPartyVerifier.verify` signature).
- Fix: `Cascade._score` now **never constructs a fresh `KeywordMatcher`**.
  Every stage is scored with the injected `self.matcher`
  (`best_match(text, floor=0.0)` -> similarity, or `find_matches` filtered to
  the requested normalized keywords when `run(keywords=...)` differs), so
  aliases, learned substitution costs, thresholds and per-name thresholds
  carried by the matcher are the ones used; the old hard-coded
  `threshold=0.01` fresh matcher was removed.  Level constants and per-level
  threshold defaults are imported from `audio_whisper/calibration.py` (single
  source of truth); `CascadeConfig` accepts per-level threshold overrides.
  **Cascade default behaviour is unchanged**: the defaults stay
  `grey_low=0.60` / `grey_high=0.85` because no held-out result in
  `eval/mission_e/results` justifies changing them.
- Counting-matcher regression tests in `tests/test_mission_e_core.py` verify
  call counts equal stages run, alias-only escalation, high per-name threshold
  rejection, no alias leakage and keyword-subset filtering.
- Measured on the guest (real cached tiny CPU light pass, 132 clips):
  mean latency 0.718822 s/clip, mean RTF **0.340118**, max RSS **~515 MB**.
  Heavy model weight unavailable offline -> **NOT MEASURED**; third-party STT
  without keys/spending -> **NOT MEASURED / mocked**.  Kept **OFF** by default.

## Item 8 — two streams

- New `audio_whisper/two_streams.py`: loopback/mic source labels, timestamps,
  text similarity + time-window de-duplication, merged source labels
  (`loopback+mic`), counts/by_source helpers, transcript integration.
- Fix: de-duplication is now **cross-stream only**.  A new detection is merged
  into an existing one only when its source is not already in
  `existing.sources` (i.e. it comes from the other stream), and keyword, time
  window and text similarity match.  Previously the loop merged any
  same-keyword detection within the window regardless of stream, collapsing
  same-source repeats and blank-text repeats (the previous same-stream
  collapsing was a defect and is now fixed).  Same-source repeats within the
  window are separate accepted detections; the same event heard on loopback
  and mic is still counted once with merged `sources`, best-score merge and
  duplicate/accepted counters.
- Regression tests prove cross-stream merging (loopback+mic -> one detection
  counted once), same-source mic repeats kept including blank text (mutation
  guard: removing the stream check fails the test), far-apart times and
  different keywords kept, and `feed_transcript` from both streams of the same
  transcript counted once.  The measured runner check remains valid for its
  cross-stream case: duplicate_suppressed true, unique detections 1, merged
  sources `["loopback","mic"]`, duplicates received 1.  Kept **OFF** (not a
  detection default).

## Item 9 — docs, diagnostic and standalone build

- **2-minute diagnostic**: `audio_whisper/diagnose.py`
  (`python3 -m audio_whisper.diagnose --duration 120 --names "A,B,C"`) records
  noisy audio, chunks it, transcribes with the exact real
  `Transcriber.transcribe` signature and prints a numeric report (duration,
  RMS/peak dBFS, SNR estimate, silence/clipping fractions, per-name matches,
  RTF, RAM).  Tested with fake audio source + signature-exact fake transcriber
  for 120 s (24 chunks, numeric report JSON verified); real microphone/model
  hardware remains NOT_LIVE_VERIFIED.
- **Vietnamese docs**: `docs/site/index.html` (static HTML) + `docs/site/build.py`
  + `docs/site/content.md` covering install (Linux/Windows), usage, Discord
  webhook, API keys, privacy warning, troubleshooting and the 2-minute
  diagnostic; build script tested to a temp output.  Real offscreen
  `MainWindow` / `AliasReviewDialog` screenshots (including the new
  Correct/Incorrect buttons; no keys or webhooks) are committed under
  `docs/site/img/*.png` and referenced with `<img src alt>`; the built HTML
  test checks at least three image tags whose files exist.
  The three
  screenshots are regenerated reproducibly (offscreen, no model, no network)
  with the dedicated script:

  ```
  python3 scripts/capture_doc_screenshots.py --output-dir <dir>
  ```

  then copying `main_window.png`, `matches_feedback.png` and
  `alias_review.png` from `<dir>` into `docs/site/img/` and rebuilding the
  site with `python3 docs/site/build.py`.  The script asserts 1366x768,
  non-blank PNGs (each <=200 KB), >=4 fully visible match rows with non-empty
  Evidence, a Level and loopback/mic Sources, and that no confirm-level
  ('xác nhận') example is a loose partial-span match.
- **Standalone build**: `packaging/standalone/BUILD.md`, PyInstaller spec,
  Linux/Windows build scripts, Nuitka alternative and
  `.github/workflows/standalone.yml`.
  **Linux MEASURED on the guest (report-only evidence for this wiring job)**:
  PyInstaller 6.22.3 / Python 3.13.5 built
  `$AGENTOS_SCRATCH/standalone-linux/dist/audio-whisper-standalone`, smoke test
  `QT_QPA_PLATFORM=offscreen ... --smoke-test` printed
  `audio-whisper smoke-test OK version=2.0.0`, no `model.bin` bundled, folder
  size **542 MB**.  Optional XCB system library warnings noted (offscreen test
  unaffected).  **Windows NOT_LIVE_VERIFIED** (recipe + CI only).  Model-bundling
  policy: weights never bundled; no unsigned kernel drivers.
- **Requirements**: `requirements.txt` declares `requests>=2.28` (plus existing
  deps); `tests/test_requirements_declared.py` AST-walks
  `audio_whisper/`, `tools/`, `scripts/`, maps imports to distributions,
  checks requirements/extras and includes the negative test proving it fails
  when `requests` is removed.

## UI/docs fixes (this increment)

Scope: GUI/docs polish only; no feature-flag value, default, metric, results
JSON or tracked test data changed; all Mission E modules stay wired and OFF.

1. **Keyword matches table clipping** (`audio_whisper/gui.py`): every column of
   the 11-column table now has an explicit resize policy (columns 0, 1, 2 and
   4–10 `ResizeToContents`, column 3 `Stretch`,
   `horizontalHeader().setMinimumSectionSize(60)`), `resizeColumnsToContents()`
   runs after every row append, each Correct/Incorrect feedback button is
   pinned to its `sizeHint` width, and the matches box minimum height is
   raised so >=4 whole rows (with the Feedback buttons) stay visible at
   1366x768 and 1920x1080.  Previously the ~100 px Feedback column elided
   "Incorrect" to "ncorrec".
2. **Reproducible docs screenshots**: new
   `scripts/capture_doc_screenshots.py` (`QT_QPA_PLATFORM=offscreen`, no
   model, no network, argparse `--output-dir`) builds the real `MainWindow`
   and `AliasReviewDialog`, feeds >=4 real match rows with non-empty
   Evidence, a Level and loopback/mic Sources, writes only under
   `--output-dir`, asserts non-blank 1366x768 PNGs <=200 KB (non-zero exit on
   failure) and was run into `docs/site/img/` followed by
   `python3 docs/site/build.py`.
3. **No partial-span 'xác nhận' headline**: the screenshot examples use
   full-name and small-mishearing confirm rows (e.g. `Nguyễn Wan An` on
   `Nguyễn Văn An`, `thiêu văng bóng em` on `thiếu vắng bóng em`); a loose
   partial span such as `Cao Minh Quốc Thái` on `quốc tài` is not shown as a
   confirm example, and `docs/site/content.md` documents the convention.
   Thresholds unchanged.
4. **AliasReviewDialog**: subtitle "Đang chờ duyệt: N", 4 columns
   `Keyword | Alias | Status (Chờ duyệt / Đã duyệt) | Evidence count`
   (last column Stretch, others ResizeToContents), minimum size 720x420,
   wrapped info label, buttons not clipped at 1366x768; population from
   `runtime.pending_aliases()` and approve/reject behaviour unchanged.
5. New offscreen Qt regression tests in `tests/test_mission_e_docs_ui.py`
   cover the feedback column at both resolutions, the alias dialog columns/
   size/actions with a tmp `FeedbackStore`, the capture script run via
   `--output-dir` into `tmp_path`, and the committed 1366x768 docs-site PNGs.

## Item-by-item status and left-OFF methods

| Item | Status | Evidence |
|---|---|---|
| 1 eval set (noise/RIR/codec/SNR/negatives/splits) | MEASURED (guest CPU) | `eval/mission_e/README.md`, generator tests |
| 2 multi-hyp + learned costs | MEASURED, held-out point 3/36 vs 2/36, 0 FP/h; paired CI lower bound 0.0 -> **OFF** | `multihyp.py`, `learned_costs.json`, `baseline_vs_new.json` |
| 3 acoustic KWS (CPU) | MEASURED; recall 0 at baseline FP level; **OFF** | `acoustic_kws.py`, results |
| 4 alias generation | MEASURED; 1 confirmed alias, no recall gain; **OFF** | `aliases.py`, `alias_generation.json` |
| 5 calibration + 3 levels + PR | MEASURED; 3 TP/0 FP held-out point; paired CI lower bound 0.0 -> **OFF** | `calibration.py`, results |
| 6 user feedback | Implemented + tests (local SQLite); wired into GUI Correct/Incorrect buttons + per-name thresholds + alias review dialog | `feedback.py`, `runtime.py`, `gui.py`, `test_mission_e_core.py` |
| 7 cascade | Light MEASURED (RTF 0.340118, RSS ~515 MB, latency 0.718822 s); heavy/3rd-party NOT MEASURED; **OFF** | `cascade.py`, results, tests |
| 8 two streams | Implemented + regression test no double counting; **OFF** | `two_streams.py`, `test_mission_e_core.py` |
| 9 diagnostic/docs/standalone/requirements | Diagnostic + docs build MEASURED; Linux standalone 542 MB smoke OK; Windows NOT_LIVE_VERIFIED | `diagnose.py`, `docs/site/`, `packaging/standalone/`, tests |

**Left OFF**: every Mission E method — `multihyp_learned` and `calibration`
(held-out point advantage is 1 clip and the paired bootstrap 95% CI lower
bound of the recall gain is 0.0, not > 0), `alias_boosted` (no gain),
`acoustic_kws` (0 recall and FP > 0), `cascade` (heavy/3rd-party NOT
MEASURED) and `two_streams` (not a recall/FP default; source labelling and
cross-stream de-duplication are wired into the runtime unconditionally as
infrastructure).  `feature_flags.py` is the single source of truth and
`eval/mission_e/run_eval.py` reads it when writing
`results/baseline_vs_new.json`; `new_default_method` is `baseline_D` and
Mission D defaults are unchanged.

## Statistical-weakness limitation

The HELD-OUT split has only **68 clips**, **36 positives** and **17 clips per
SNR level** (10/5/0/−5 dB); TUNE has 64 clips (32 positive).  A single clip
changes recall by 1/36 ≈ 0.028, so per-SNR and per-name estimates are very
noisy, bootstrap intervals are wide/overlap, and the observed 1-clip
`multihyp_learned`/`calibration` gain has a paired 95% CI lower bound of 0.0.
The result is therefore a small comparative CPU measurement on cached
tiny/int8 and TTS-dominated target clips, not evidence that any method
generalises to real noisy Zoom meetings; no method is promoted to default.
Heavy-model escalation and third-party STT remain mocked/NOT MEASURED, and
Windows/GPU/Zoom/real-provider behaviour remains NOT_LIVE_VERIFIED.

## Tests

Run on the guest VM: `QT_QPA_PLATFORM=offscreen python3 -m pytest -q`.
Full suite result: **501 passed, 1 skipped** (1 skip is the pre-existing
real faster-whisper download test in the system Python, where faster-whisper is
not installed; pre-existing tests all pass).  New tests:
`tests/test_requirements_declared.py`, `tests/test_mission_e_core.py`,
`tests/test_mission_e_eval.py`, `tests/test_mission_e_runtime.py`
(runtime-file wiring references, feature_flags <-> results JSON <-> runtime
consumption, paired-bootstrap lower-bound policy, two-stream loopback+mic
dedup in stats and CSV, feedback threshold/alias path, grey-zone cascade with
mocked heavy/provider, offscreen Qt Correct/Incorrect buttons + alias dialog,
and >=3 real docs-site screenshots).  Tests write only to
`tmp_path`/scratch and do not modify tracked files; fakes use exact real
signatures (checked with `inspect.signature`) and no `except TypeError`
transcribe retry was added.

## Remaining not-measured / not-live-verified

- PhoWhisper, PhoASR, VietLyrics and large-v3-turbo real-model accuracy on
  this set: **NOT MEASURED** (weights not downloaded/available offline).
- Windows GUI/WASAPI, GPU/CUDA, real Zoom loopback, real Discord webhooks and
  real Groq/Google/Azure STT: **NOT_LIVE_VERIFIED**.
- Heavy cascade model and third-party escalation latency/cost: **NOT MEASURED**
  (mocked fakes only).
