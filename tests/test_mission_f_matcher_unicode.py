"""Mission F matcher Unicode-vowel fix tests (real ``KeywordMatcher``).

Regression for the frozen matcher defect: ``_decompose_syllable``
NFC-recomposed precomposed Vietnamese vowels but ``_VOWELS`` only listed ASCII
letters, leaving their rhyme empty and bypassing the mismatch cap.
"""
from __future__ import annotations

import importlib.util
import sys
import unicodedata
from pathlib import Path

import pytest

from audio_whisper import matcher as matcher_mod
from audio_whisper.matcher import (
    KeywordMatcher,
    phonetic_syllable_score,
    syllable_score,
    window_similarity,
)

ROOT = Path(__file__).resolve().parents[1]
MISSION_F_DIR = ROOT / "eval" / "mission_f"


def _load_lkg_matcher():
    spec = importlib.util.spec_from_file_location(
        "mission_f_lkg_matcher_unicode_test", MISSION_F_DIR / "lkg_matcher.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_vowel_decomposition_sees_precomposed_vietnamese_vowels():
    assert matcher_mod._decompose_syllable("cô") == ("c", "ô", "")
    assert matcher_mod._decompose_syllable("công") == ("c", "ông", "")
    assert matcher_mod._decompose_syllable("có") == ("c", "o", "\u0301")
    assert matcher_mod._decompose_syllable("co") == ("c", "o", "")
    assert matcher_mod._decompose_syllable("quốc") == ("qu", "ôc", "\u0301")
    assert matcher_mod._decompose_syllable("quoc") == ("qu", "oc", "")
    for syllable in ("cô", "công", "quốc"):
        _onset, rhyme, _tone = matcher_mod._decompose_syllable(syllable)
        assert rhyme, syllable


def test_cong_gai_and_co_quai_are_below_threshold_and_rejected():
    assert window_similarity("cô gái", "công gái")[0] < 0.80
    assert window_similarity("cô gái", "cô quái")[0] < 0.80
    matcher = KeywordMatcher(["cô gái"], threshold=0.80)
    assert matcher.find_matches("công gái") == []
    assert matcher.find_matches("cô quái") == []
    assert matcher.match_keyword("cô gái", "công gái") is None
    assert matcher.match_keyword("cô gái", "cô quái") is None


def test_positive_and_folded_variants_match_as_lkg():
    matcher = KeywordMatcher(["cô gái"], threshold=0.80)
    exact = matcher.find_matches("cô gái")
    assert len(exact) == 1 and exact[0].similarity == pytest.approx(1.0)
    folded = matcher.find_matches("co gai")
    assert len(folded) == 1 and folded[0].similarity == pytest.approx(0.95)
    # Tone-only variant "cố gái" keeps matching at 1.0 as before.  "có gái"
    # differs in vowel quality (o vs ô) as well as tone, so the LKG matcher
    # rejected it at 0.80; the fix preserves that decision unchanged.
    assert matcher.find_matches("cố gái")
    lkg = _load_lkg_matcher().KeywordMatcher(["cô gái"], threshold=0.80)
    for text in ("cô gái", "có gái", "co gai"):
        assert bool(matcher.find_matches(text)) == bool(lkg.find_matches(text)), text
    assert matcher.find_matches("có gái") == []


def test_quoc_folded_asr_behaviour_unchanged():
    assert syllable_score("quốc", "quoc") == pytest.approx(0.90)
    assert phonetic_syllable_score("Quốc", "quoc") == pytest.approx(0.90)
    matcher = KeywordMatcher(["quốc tài"], threshold=0.80)
    matches = matcher.find_matches("quoc tai")
    assert len(matches) == 1 and matches[0].similarity == pytest.approx(0.95)
    assert window_similarity("quốc tài", "quoc tai")[0] == pytest.approx(0.95)


def test_empty_rhyme_is_never_rhyme_equality():
    assert matcher_mod._hard_syllable_mismatch("ng", "ngh") is True
    assert matcher_mod._hard_syllable_mismatch("b", "c") is True
    assert matcher_mod._hard_syllable_mismatch("ng", "cô") is True


@pytest.mark.parametrize(
    "text",
    [
        "Trong ngăn kéo không có gì cả.",
        "Cô con gái nhỏ đang chơi ngoài sân.",
        "Chả có gì hết trong tủ lạnh.",
        "Cô Công gái nhô bán chơi vai sơn",
        "Cô quái hạ bí chụp tạy nửa",
        unicodedata.normalize("NFD", "Cô con gái nhỏ đang chơi ngoài sân."),
    ],
)
def test_vietnamese_diacritic_and_garbled_hard_negatives_rejected(text):
    """Hard negatives must not match after NFC/NFD diacritics or ASR garble."""
    matcher = KeywordMatcher(["Cao Minh", "Thảo Vy", "cô gái"], threshold=0.80)
    assert matcher.find_matches(text) == [], (text, matcher.find_matches(text))


def test_diacritic_positive_targets_match_real_matcher():
    matcher = KeywordMatcher(["Cao Minh", "Thảo Vy", "cô gái"], threshold=0.80)
    for keyword, text in (
        ("Cao Minh", "Cao Minh vừa gọi điện cho tôi lúc trưa."),
        ("Thảo Vy", "Anh Thảo Vy sẽ đến phòng họp lúc bảy giờ."),
        ("cô gái", "Cô gái đứng cạnh cửa sổ từ sáng."),
    ):
        matches = matcher.find_matches(text)
        assert [m.keyword for m in matches] == [keyword], (text, matches)
        assert matches[0].similarity >= 0.80
