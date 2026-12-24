# Mission E frozen tree — authorized change record

- Base LKG: `dc3de0e02be6017c68be194beb7f130cfcf2390b`
- Manifest: `eval/mission_f/frozen_hashes.json` (39 files; no files dropped)
- Check: `eval/mission_f/check_frozen.py`

## Exactly one authorised file: `audio_whisper/matcher.py`

- Base sha256: `fc8167e5266d7bed21852c752eaa9d1e293d76834807b23c60e98bb4f06827d9`
- New sha256: `c86d461cfba3af196d0030a2934877da11ff50775f3d3038d7574935995597ab`

### Diff rationale

`_decompose_syllable` NFC-recomposes syllables after stripping tone marks, but
`_VOWELS = frozenset("aeiouy")` was ASCII-only. Precomposed Vietnamese
vowel-quality letters (`ă â ê ô ơ ư`) were therefore not seen as vowels, the
rhyme came back empty, and `_hard_syllable_mismatch` treated two empty rhymes
as equal, bypassing `_RHYME_MISMATCH_CAP = 0.79`. The fix:

1. recognizes the precomposed vowel-quality letters as vowels;
2. never treats an empty rhyme on either side as rhyme equality;
3. caps a non-confusable onset mismatch to the grey zone (below the 0.80
   match threshold) so `cô quái` is rejected while confusable ASR variants
   (`t`/`th`, `s`/`x`, ...) remain unchanged;
4. keeps the historical whole-syllable onset key for the `ươ` diphthong so
   the persisted Mission E learned-cost table (`eval/mission_e/results/
   learned_costs.json`) still resolves; all compilation/frozen tests pass.

### Evidence

`eval/mission_f/REPORT.md` held-out false positives at threshold 0.80:
`"Công gái"` scored 0.85 vs keyword `"cô gái"` (keyword-free FP) and
`"Cô quái"` scored 0.814286 (wrong-target FP). After the fix both score 0.79
and are rejected. Regression tests: `tests/test_mission_f_matcher_unicode.py`.

All other 38 files in `eval/mission_f/frozen_hashes.json` are unchanged from
LKG; no Mission E deliverable was rewritten or weakened.
