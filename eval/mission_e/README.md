# Mission E evaluation set (`eval/mission_e`)

Purpose: a fixed, deterministic, seeded evaluation corpus that lets us
**measure** noisy-scene proper-name/keyword detection for the Mission D
baseline and for every Mission E method, on the **same data**, with TUNE and
HELD-OUT splits that never mix.

## 1. Sources and licences

| Material | Source | Licence | How used |
|---|---|---|---|
| Real human speech | VIVOS corpus (AILAB, HCMUS), read-only local cache `/opt/mission_e_cache/vivos` | **CC BY-NC-SA 4.0** (see `COPYING` in the cache) | target-bearing real utterances ("cô gái"), non-target filler speech, babble noise beds. Never redistributed in this repo: audio stays under `AGENTOS_SCRATCH` |
| Primary TTS | piper `vi_VN-vais1000-medium` (rhasspy/piper-voices), 3 speaking rates | MIT (voice model); evaluation-time use only, audio never redistributed | proper-name target carriers, hard negatives. espeak-ng (`vi` variants, GPL-3.0) stays as the documented fallback engine and is used for multi-voice alias generation |
| Fallback TTS | espeak-ng `vi`, `vi-vn-x-central`, `vi-vn-x-south` at 130/155/175 wpm | GPL-3.0 (tool, not bundled) | alias generation; only engine when piper is unavailable |
| Whisper tiny/base | Systran/faster-whisper (HF) | MIT | ASR under test |
| ffmpeg libopus | ffmpeg | (L)GPL depending on build | Zoom-like 12 kbps Opus round-trip |
| PhoWhisper | VinAI (HF) | BSD-3-Clause | documented as an in-app-download candidate only, **not bundled** |
| PhoASR (Qualcomm, EACL 2026) | Qualcomm | **licence unverified** | in-app download only, never bundled |

Real-speech availability: the VIVOS cache was found locally, so `real_speech:
true` for every clip whose speech is VIVOS audio.  Engine choice was measured:
espeak-ng Vietnamese is so robotic that Whisper tiny mis-hears nearly every
carrier sentence (measured on this VM), so piper `vi_VN-vais1000-medium` is the
primary TTS engine and espeak-ng remains the fallback and the multi-voice
engine for alias generation. The VIVOS *test* portion
available in the cache (80 clips, speakers VIVOSDEV01/02) contains no target
keywords, so **held-out target-bearing clips are espeak-ng TTS** (`tts_fallback:
true`, `real_speech: false`); held-out *real* VIVOS speech is still used for
filler/noise/fleeing negatives. We never claim real speech where TTS was used.

## 2. Noise / channel matrix per clip

* Speech passes a seeded synthetic RIR (exponential tail ~0.13 s, 3 early taps).
* One noise bed per clip, cycling: VIVOS babble, keyboard clicks, room noise,
  keyboard+room.
* SNR of the mix: **10 / 5 / 0 / -5 dB**.
* Half the clips additionally go through the Zoom-like codec: ffmpeg libopus
  12 kbps mono 16 kHz, seeded 8 % frame loss on the decoded stream, then simple
  RMS AGC (`condition: "codec"`; the rest is `condition: "mic"`).

## 3. Targets and hard negatives

* Targets (names): `Quốc Thái`, `Cao Minh`, `Minh Châu`, `Thảo Vy`.
* Targets (keywords): `cô gái`, `thiếu vắng bóng em`.
* Hard negatives: `có gì cả` and `con gái` (confusable with `cô gái`),
  `hay subscribe cho kênh` (hallucination bait), music tones, digital silence,
  plus real VIVOS filler speech that contains no target.

## 4. Splits

* `tune` — built from VIVOS **train** prompts (or TTS when no real material).
* `heldout` — built from VIVOS **test** prompts (or TTS), so prompt text and
  speakers never cross splits.
* Default size: 12 positive + 6 negative clips per SNR level per split = **72
  clips per split, 144 total** (roughly 12+ minutes of audio). The generator is
  scaleable (`--positive-per-snr`, `--negative-per-snr`).
* Manifests: `tune_manifest.json` and `heldout_manifest.json` are written next
  to the generated audio under `AGENTOS_SCRATCH` (never tracked). Each entry
  has `id`, `text`, `targets`, `negatives`, `snr_db`, `condition`, `noise`,
  `source`, `source_id`, `real_speech`, `tts_fallback`, `duration_s`, `sha256`.
* Zero-overlap is asserted **by `id` and by `sha256`** in the test suite.
* Measured split sizes on the guest run: TUNE 64 clips (32 positive / 32
  hard-negative) and HELD-OUT 68 clips (36 positive / 32 hard-negative, 17
  clips per SNR level).
* **Statistical-weakness limitation**: HELD-OUT has only 68 clips, 36
  positives and 17 per SNR (10/5/0/−5 dB), so one clip changes recall by
  1/36 ≈ 0.028.  The measured 3/36 vs 2/36 point gain for
  `multihyp_learned`/`calibration` has a paired bootstrap 95% CI lower bound
  of 0.0 (not > 0); all Mission E methods stay **OFF** behind flags in
  `audio_whisper/feature_flags.py` and Mission D defaults are unchanged.
  Numbers are CPU tiny-model/TTS-dominated measurements, not a claim about
  real noisy Zoom meetings.

## 5. Usage

```bash
python3 eval/mission_e/generate_dataset.py --out "$AGENTOS_SCRATCH"   # dataset
python3 eval/mission_e/run_eval.py --out "$AGENTOS_SCRATCH"          # baseline + methods
```

Everything deterministic from `seed` (default 20261218). No network is needed
when the VIVOS cache and the faster-whisper tiny model are cached; otherwise
the script states exactly what was unavailable instead of pretending.
