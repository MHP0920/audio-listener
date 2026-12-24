# Mission F — evaluation design and rerun guide

Base LKG: `dc3de0e02be6017c68be194beb7f130cfcf2390b` (Mission E frozen; the
only authorised change is the evidenced Unicode vowel fix in
`audio_whisper/matcher.py`, recorded in `frozen_hashes.json` and
`records/frozen-mission-e.md`; existing tests and `eval/mission_e/**` are
unchanged). This directory holds JOB 0 facts, the committed split, the seeded
dataset builder, the deterministic eval harness, the vendored verbatim LKG
matcher (`lkg_matcher.py`, used only for baseline scoring), and the
results/report.

## Split rule (fixed before tuning, committed in `split_manifest.json`)

- Seed `20261219`. Assignment uses stable SHA-256 ordering of
  `(seed, salt, item)`; the first half of the hash-sorted items is `dev`, the
  remainder is `heldout`.
- **VIVOS real speech**: split by speaker id. Actual cached speakers:
  `dev = [VIVOSDEV01, VIVOSSPK01, VIVOSSPK03, VIVOSSPK08]`,
  `heldout = [VIVOSDEV02, VIVOSSPK02, VIVOSSPK04, VIVOSSPK07]`. No speaker and
  therefore no speaker-prefixed utterance id can cross splits (790 utterance
  ids per split, hashes recorded in `split_manifest.json`).
- **TTS engines**: piper length scales and espeak-ng voice/speed pairs are
  hash-split (`4` dev / `5` held-out) and never shared.
- **Carrier sentence templates**: split per target by hash so the exact
  text+voice recording triple never crosses splits.
- **Noise seeds**: dev draws from `100000..199999`, held-out from
  `200000..299999`; every clip records its `noise_seed`.
- `split.check_no_leakage(manifest)` raises on any shared speaker, utterance
  id, TTS engine, carrier text, noise seed/range, or per-clip record field.
  `build_dataset.py` calls it on every generated dataset and the harness reports
  `leakage_check` in each results set block.

## Noise / Zoom-like conditions

Built by `build_dataset.py` (seeded, audio only under `$AGENTOS_SCRATCH`):

- Targets: `Cao Minh`, `Thảo Vy`, `cô gái` (3 classes).
- Background noise: `babble`, `keyboard`, `room` at **SNR 10 / 5 / 0 / -5 dB**.
- Overlap: no overlap and an overlapping second speaker at **SIR 3.0 dB**
  drawn from the same split's disjoint VIVOS speaker pool.
- RIR: seeded synthetic room impulse response per clip.
- Zoom-like chain: every clip goes through FFmpeg `libopus` **16 kbit/s**,
  **3%** seeded 20 ms packet loss, and AGC.
- Grid: 3 targets × 4 SNRs × 3 noises × 2 overlap conditions × 5 reps =
  **360 positive clips per split** (720 across dev+heldout, >600 F8 target).
  Positive target audio is multi-voice piper/espeak-ng TTS (honestly labelled
  `tts_fallback=true`); real VIVOS speech from each split's disjoint speakers
  supplies keyword-free filler and overlapping speech with `real_speech=true`.
- Keyword-free negatives: **90 clips × 20 s = 30.0 minutes per split** (60 min
  total), covering hard negatives (`có gì cả`, `con gái`, subscribe bait),
  VIVOS filler speech, music and silence, all codec/noise processed.
- Legal sources: VIVOS CC BY-NC-SA 4.0 read-only cache (not redistributed),
  piper/espeak-ng TTS, FFmpeg build-time codec; Whisper CT2 models MIT
  (tiny/small/medium/turbo cached); no data is committed into git.

## Metrics and target rule

- `TP` = expected target(s) detected; `FP` = detected target(s) not expected
  (including wrong targets on positive clips and any detections on keyword-free
  clips); `FN` = expected targets not detected.
- `precision = TP/(TP+FP)`, `recall = TP/(TP+FN)`,
  `F1 = 2TP/(2TP+FP+FN)` (0 when denominator is 0).
- `fp_per_hour` = keyword-free-clip false positives / keyword-free hours
  (primary); `fp_all_per_hour` over all clips is also recorded.
- Per-class counts/recall/precision/F1 for each of the 3 targets.
- Bootstrap 95% CIs: reuses Mission E `bootstrap_metrics` (imported, never
  edited) plus seeded F1 bootstrap; `n_boot=1000`, fixed seeds.
- Repeated-run variance: `--runs 3` (default) records per-run metrics and
  population variance; the first run decodes cold and saves transcripts to a
  scratch cache, later runs may reuse the cache (as allowed by the contract).
- `baseline_and_final.json` stores per-clip outcomes compactly in
  `outcomes_compact` (one character per clip for expected/detected target
  masks in manifest order) so paired bootstrap CIs are self-contained and the
  JSON stays small; `decode_outcomes` reconstructs identical row order for the
  paired comparison on any rerun.
- Target rule (F8): held-out **F1 gain >= max(0.05, 2 × paired-bootstrap SE)**
  with paired 95% CI lower bound > 0 and keyword-free FP/hour not worse than
  baseline. The harness also reports paired recall gain from Mission E
  `paired_bootstrap_gain`.

## Commands

Environment (creates/reuses `${AGENTOS_SCRATCH:-/tmp}/mf_venv` and prints the
python path; no bare `python` is assumed):

```bash
PY="$(bash eval/mission_f/bootstrap_env.sh)"   # from the audio-whisper repo root
echo "$PY"
```

Baseline rows are scored with `lkg_matcher.py` (verbatim body sha256
`fc8167e5…` from LKG `dc3de0e`; vendored file sha256 recorded in
`meta.lkg_matcher_sha256`), new rows with `audio_whisper.matcher`. Corrupt
existing results JSON makes `_merge_output` raise `ValueError` loudly.

Frozen-tree check without git (`audio_whisper/**` and `eval/mission_e/**`
against `frozen_hashes.json` captured from LKG `dc3de0e`):

```bash
"$PY" eval/mission_f/check_frozen.py
```

Dataset (scratch only; audio and manifests are never committed):

```bash
"$PY" eval/mission_f/split.py --vivos-dir /opt/mission_e_cache/vivos
"$PY" eval/mission_f/build_dataset.py --out "$AGENTOS_SCRATCH/mission_f_dataset"
```

Model snapshots are looked up only in explicit local roots (`--scratch`,
`AGENTOS_SCRATCH`, `MISSION_F_MODEL_HUB`, `HF_HOME`, and the stable shared
`/opt/mission_e_cache/hf/hub`); no other job's scratch directory is searched.
Point directly at a snapshot with `--new-model-path` / `MISSION_F_NEW_MODEL_PATH`
(new) or `MISSION_F_WHISPER_MODEL` (LKG tiny) when models live elsewhere.

Baseline LKG (tiny, no hotwords) and final (small CT2, hotwords/initial_prompt
disabled per measured dev F6 FP result), writing the `baseline` and `final`
blocks plus top-level `comparison` with paired bootstrap F1/recall gain:

```bash
"$PY" eval/mission_f/run_eval.py --version lkg --split both \
  --out eval/mission_f/results/baseline_and_final.json \
  --seed 20261219 --scratch "$AGENTOS_SCRATCH" \
  --dataset "$AGENTOS_SCRATCH/mission_f_dataset"
"$PY" eval/mission_f/run_eval.py --version new --split both \
  --new-model small --no-new-hotwords --no-new-initial-prompt \
  --out eval/mission_f/results/baseline_and_final.json \
  --seed 20261219 --scratch "$AGENTOS_SCRATCH" \
  --dataset "$AGENTOS_SCRATCH/mission_f_dataset"
```

The `new` CLI still supports hotwords/initial_prompt from the keyword list
(omit `--no-new-*`); F6 measured keyword-free FPs on dev (hotwords 64 FP/h,
initial_prompt 70 FP/h, both 170 FP/h vs baseline 0 over 30 min), so the
reported final configuration disables them. F7 measured denoise ON/OFF via
`audio_whisper.denoise.apply_denoise` (DeepFilterNet unavailable in this
environment): no recall gain and 4 FP/h vs 0, so denoise stays OFF.
`--new-model turbo` selects the large-v3-turbo CT2 path. Threshold is fixed at
the default 0.80 from the dev noise analysis before held-out scoring (see
REPORT.md); no held-out tuning is performed. Rerun tolerance: metric fields
(counts, precision, recall, F1, CIs, paired gain, leak check) reproduce
exactly on the same dataset/cache; only wall-clock/timing fields may vary
between reruns. Tests:

```bash
"$PY" -m pytest -q tests/test_mission_f_split.py tests/test_mission_f_harness.py \
  tests/test_mission_f_matcher_unicode.py tests/test_mission_f_traceability.py
```

`tests/test_mission_f_traceability.py` is the automated evidence check for
JOB 0 traceability (`facts_job0.md`/`facts_job0.json` completeness and
plan-to-results consistency), bottleneck evidence (citation resolution,
directions/trade-offs, measured-table agreement with
`results/baseline_and_final.json`), committed split-rule usage, and
counts/CI/repeated-run-variance schema of the committed results file.

Committed re-runnable evidence validator (fast, no audio/model decoding; also
exercised by the tests):

```bash
"$PY" eval/mission_f/check_facts_job0.py
```

It validates F1-F8 commands/outputs/verdicts/justifications and plan/README
section mappings, JSON-vs-markdown fact/verdict agreement, citation path/line
resolution, numeric self-consistency of the recorded F5-F8 measurements,
overturned/blocked reflection, the REPORT.md "Limitations and attribution"
section, LKG matcher provenance/limitation, and the machine-checkable A/B/C
direction table.
