"""Syllable-aware fuzzy keyword matching for Vietnamese (and other) text.

The matcher no longer compares whole strings character-by-character.  A
keyword is split into syllables (Vietnamese is space delimited) and every
syllable is decomposed into its onset, rhyme and tone.  Equal-length windows
are slid across the transcript, including text supplied as previous context,
and the mean per-syllable score is used.  This makes ``cô gái`` reject both
``có gì cả`` and ``con gái`` while still accepting tone/diacritic-only
differences such as ``thiêu văng bóng em`` for ``thiếu vắng bóng em``.

Each match also carries the exact character span in the searched text so the
GUI can highlight precisely what matched.

Mission E wiring: the single ``KeywordMatcher`` instance is built by
``runtime.MissionERuntime.build_matcher`` and injected into ``cascade.Cascade``;
per-name thresholds and approved aliases come from the ``feedback`` store,
substitution costs from ``multihyp``, level probabilities from ``calibration``
and stream labels/de-duplication from ``two_streams``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterable, Sequence

try:  # rapidfuzz is optional; difflib keeps the module dependency-free
    from rapidfuzz import fuzz as _rf_fuzz
except Exception:  # pragma: no cover - exercised only when rapidfuzz is absent
    _rf_fuzz = None

DEFAULT_THRESHOLD = 0.80
SINGLE_SYLLABLE_THRESHOLD = 0.95
_TONE_MARKS = frozenset({"\u0300", "\u0301", "\u0303", "\u0309", "\u0323"})
# ``_decompose_syllable`` NFC-recomposes after stripping tone marks, so the
# vowel scan must recognise the precomposed Vietnamese vowel-quality letters
# (ă â ê ô ơ ư) as vowels too; otherwise their rhyme becomes "".
_VOWELS = frozenset("aeiouyăâêôơư")
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_SPACE_RE = re.compile(r"[\s_]+", re.UNICODE)


def strip_accents(text: str) -> str:
    """Return *text* without Vietnamese/Unicode combining accents."""
    folded = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", folded)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize(text: str) -> str:
    """Lowercase, accent-fold and collapse punctuation/whitespace."""
    if not text:
        return ""
    folded = strip_accents(str(text)).casefold()
    folded = re.sub(r"[^\w\s]+", " ", folded, flags=re.UNICODE)
    folded = _SPACE_RE.sub(" ", folded)
    return folded.strip()


def parse_keywords(keywords: str | Iterable[str] | None) -> list[str]:
    """Accept a comma/newline separated string or an iterable of keywords."""
    if keywords is None:
        return []
    if isinstance(keywords, str):
        candidates = re.split(r"[,;\n\r]+", keywords)
    else:
        candidates = []
        for item in keywords:
            if isinstance(item, str):
                candidates.extend(re.split(r"[,;\n\r]+", item))
            elif item is not None:
                candidates.append(str(item))
    result: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        clean = candidate.strip()
        if not clean:
            continue
        key = normalize(clean)
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(clean)
    return result


# --------------------------------------------------------------- syllables
def _decompose_syllable(syllable: str) -> tuple[str, str, str]:
    """Split one syllable into ``(onset, rhyme, tone)``.

    The tone is one of the five Vietnamese combining marks.  Vowel-quality
    marks (breve, circumflex, horn) stay in the rhyme because ``o`` and ``ô``
    are different sounds, not different tones.
    """
    nfd = unicodedata.normalize("NFD", syllable.casefold())
    tone = ""
    base_chars: list[str] = []
    for char in nfd:
        if char in _TONE_MARKS:
            tone = char
        else:
            base_chars.append(char)
    base = unicodedata.normalize("NFC", "".join(base_chars))
    # Persisted Mission E learned-cost tables (eval/mission_e/results/
    # learned_costs.json) were learned while the old ASCII-only vowel scan
    # keyed ươ-diphthong syllables as whole-syllable onsets.  Keep that
    # legacy key so frozen learned costs still resolve; every other
    # precomposed vowel (ă â ê ô ơ ư) decomposes normally below.
    if "ươ" in base:
        return base, "", tone
    index = next((i for i, char in enumerate(base) if char in _VOWELS), None)
    if index is None:
        return base, "", tone
    onset = base[:index]
    rhyme = base[index:]
    if onset == "q" and rhyme.startswith("u"):
        onset, rhyme = "qu", rhyme[1:]
    elif onset == "g" and rhyme.startswith("i"):
        onset, rhyme = "gi", rhyme[1:]
    return onset, rhyme, tone


def _ratio(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if _rf_fuzz is not None:
        return float(_rf_fuzz.ratio(left, right)) / 100.0
    return float(SequenceMatcher(None, left, right).ratio())


def syllable_score(keyword: str, transcript: str) -> float:
    """Score one keyword syllable against one transcript syllable."""
    if not keyword or not transcript:
        return 0.0
    if keyword.casefold() == transcript.casefold():
        return 1.0
    k_onset, k_rhyme, k_tone = _decompose_syllable(keyword)
    t_onset, t_rhyme, t_tone = _decompose_syllable(transcript)
    k_base = k_onset + k_rhyme
    t_base = t_onset + t_rhyme
    if k_base == t_base:
        # Accent/case-only difference (tone marks removed): the original v3
        # matcher treated this as an exact match, so keep similarity 1.0.
        return 1.0
    if (strip_accents(keyword).casefold() == strip_accents(transcript).casefold()
            and (strip_accents(keyword) == keyword or strip_accents(transcript) == transcript)):
        # Diacritic-folded equality where the ASR side is unmarked
        # (``quoc`` for ``quốc``): a slight vowel-quality difference, never
        # 0.0 and never an exact 1.0.  Two differently marked syllables
        # (``cô`` vs ``có``) are not granted this bonus.
        return 0.90
    # Compare the tone-stripped syllable at character level.  A one-character
    # typo (``cấpp`` vs ``cấp``) keeps a high ratio, while a different vowel
    # quality or onset (``cô`` vs ``con``) stays clearly below the threshold.
    if k_onset != t_onset and k_rhyme != t_rhyme:
        # Both halves differ (``gái`` vs ``gi``): do not let a shared letter
        # make an unrelated syllable look like a typo.
        return 0.2 + 0.6 * _ratio(k_base, t_base)
    return 0.2 + 0.75 * _ratio(k_base, t_base)


def _tokenize(text: str) -> list[tuple[str, int, int]]:
    return [(match.group(0), match.start(), match.end()) for match in _TOKEN_RE.finditer(text)]


def _window_score(keyword_tokens: Sequence[str], window: Sequence[str]) -> float:
    if not keyword_tokens or len(keyword_tokens) != len(window):
        return 0.0
    scores = [syllable_score(k, t) for k, t in zip(keyword_tokens, window)]
    mean = sum(scores) / float(len(scores))
    if any(
        _hard_syllable_mismatch(k, t) or _onset_mismatch(k, t)
        for k, t in zip(keyword_tokens, window)
    ):
        return min(mean, _RHYME_MISMATCH_CAP)
    return mean


def _best_window(
    keyword: str, transcript: str
) -> tuple[float, str, int, int, str]:
    """Return ``(score, normalized_window, start, end, original_window)``."""
    keyword_tokens = _tokenize(keyword)
    if not keyword_tokens:
        return 0.0, "", -1, -1, ""
    text_tokens = _tokenize(transcript)
    size = len(keyword_tokens)
    if len(text_tokens) < size:
        return 0.0, "", -1, -1, ""
    best_score = 0.0
    best_index = -1
    k_syllables = [token for token, _s, _e in keyword_tokens]
    for index in range(0, len(text_tokens) - size + 1):
        window = text_tokens[index : index + size]
        score = _window_score(k_syllables, [token for token, _s, _e in window])
        if score > best_score:
            best_score = score
            best_index = index
            if score >= 1.0:
                break
    if best_index < 0:
        return 0.0, "", -1, -1, ""
    window = text_tokens[best_index : best_index + size]
    normalized = " ".join(normalize(token) for token, _s, _e in window)
    start = window[0][1]
    end = window[-1][2]
    original = transcript[start:end]
    return best_score, normalized, start, end, original


def _all_windows(
    keyword: str, transcript: str, threshold: float
) -> list[tuple[float, str, int, int, str]]:
    """Return every non-overlapping window at or above *threshold*.

    Every equal-length window is scored first, then a left-to-right greedy
    pass keeps non-overlapping ones.  Scoring every window (instead of taking
    a fixed stride) keeps the alignment correct when the transcript is a
    previous-chunk context joined to the current chunk.  A keyword repeated
    30 times in one segment therefore produces 30 matches instead of a single
    best one.
    """
    keyword_tokens = _tokenize(keyword)
    if not keyword_tokens:
        return []
    text_tokens = _tokenize(transcript)
    size = len(keyword_tokens)
    if len(text_tokens) < size:
        return []
    k_syllables = [token for token, _s, _e in keyword_tokens]
    candidates: list[tuple[float, str, int, int, str]] = []
    for index in range(0, len(text_tokens) - size + 1):
        window = text_tokens[index : index + size]
        score = _window_score(
            k_syllables, [token for token, _s, _e in window]
        )
        if score + 1e-12 < threshold:
            continue
        normalized = " ".join(normalize(token) for token, _s, _e in window)
        start = window[0][1]
        end = window[-1][2]
        candidates.append(
            (score, normalized, start, end, transcript[start:end])
        )
    candidates.sort(key=lambda item: (item[2], -item[0]))
    selected: list[tuple[float, str, int, int, str]] = []
    last_end = -1
    for candidate in candidates:
        if candidate[2] < last_end:  # overlaps the previous accepted match
            continue
        selected.append(candidate)
        last_end = candidate[3]
    return selected


def window_similarity(
    keyword: str, transcript: str, normalized: bool = False
) -> tuple[float, str]:
    """Best syllable-window similarity between *keyword* and *transcript*.

    Returns ``(similarity, window)`` where similarity is in ``[0.0, 1.0]`` and
    ``window`` is the normalized matched text (kept for backwards
    compatibility with the v3 API).
    """
    if normalized:
        keyword = str(keyword)
        transcript = str(transcript)
    if not keyword or not transcript:
        return 0.0, ""
    score, window, _start, _end, _original = _best_window(keyword, transcript)
    return score, window


@dataclass(frozen=True)
class KeywordMatch:
    """A keyword detection result."""

    keyword: str
    similarity: float
    text: str
    window: str = ""
    start: int = -1
    end: int = -1
    matched_text: str = ""

    @property
    def percent(self) -> float:
        return round(self.similarity * 100.0, 1)


class KeywordMatcher:
    """Match a list of keywords against a transcript."""

    def __init__(
        self,
        keywords: str | Iterable[str] | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self._keywords: list[str] = []
        self._threshold = DEFAULT_THRESHOLD
        self.set_keywords(keywords)
        self.set_threshold(threshold)

    @property
    def keywords(self) -> list[str]:
        return list(self._keywords)

    @property
    def threshold(self) -> float:
        return self._threshold

    def set_keywords(self, keywords: str | Iterable[str] | None) -> None:
        self._keywords = parse_keywords(keywords)

    def set_threshold(self, threshold: float) -> None:
        value = float(threshold)
        if 0.0 < value <= 1.0:
            self._threshold = value
        elif value > 1.0:  # allow callers to pass 0..100 percentages
            self._threshold = min(value / 100.0, 1.0)
        else:
            raise ValueError("threshold must be in (0, 1] or (0, 100]")

    def _effective_threshold(self, keyword: str) -> float:
        if len(_tokenize(keyword)) <= 1:
            return max(self._threshold, SINGLE_SYLLABLE_THRESHOLD)
        return self._threshold

    def match_keyword(self, keyword: str, transcript: str) -> KeywordMatch | None:
        score, window, start, end, original = _best_window(keyword, transcript)
        if score + 1e-12 < self._effective_threshold(keyword):
            return None
        return KeywordMatch(
            keyword=keyword,
            similarity=round(score, 6),
            text=transcript,
            window=window,
            start=start,
            end=end,
            matched_text=original,
        )

    def find_matches(self, transcript: str) -> list[KeywordMatch]:
        """Return every non-overlapping match for every keyword.

        A keyword repeated 30 times in one segment yields 30 matches.  Windows
        never overlap for the same keyword, and the scan covers the whole
        transcript including text joined across chunk boundaries.
        """
        results: list[KeywordMatch] = []
        for keyword in self._keywords:
            threshold = self._effective_threshold(keyword)
            for score, window, start, end, original in _all_windows(
                keyword, transcript, threshold
            ):
                results.append(
                    KeywordMatch(
                        keyword=keyword,
                        similarity=round(score, 6),
                        text=transcript,
                        window=window,
                        start=start,
                        end=end,
                        matched_text=original,
                    )
                )
        return results

    def find_matches_across(
        self, texts: Iterable[str], *, separator: str = " "
    ) -> list[KeywordMatch]:
        """Match over chunk boundaries by joining *texts* with one space."""
        combined = separator.join(str(text) for text in texts if str(text).strip())
        return self.find_matches(combined)

    def best_match(self, transcript: str) -> KeywordMatch | None:
        matches = self.find_matches(transcript)
        if not matches:
            return None
        return max(matches, key=lambda item: item.similarity)


__all__ = [
    "DEFAULT_THRESHOLD",
    "SINGLE_SYLLABLE_THRESHOLD",
    "KeywordMatch",
    "KeywordMatcher",
    "normalize",
    "parse_keywords",
    "strip_accents",
    "syllable_score",
    "window_similarity",
]

# ---------------------------------------------------------- v5 extension
from dataclasses import field as _field
from typing import Mapping as _Mapping

CONFUSABLE_ONSETS = (
    frozenset({"t", "th", "tr", "ch"}),
    frozenset({"d", "gi", "r"}),
    frozenset({"s", "x"}),
    frozenset({"n", "ng", "nh", "l"}),
    frozenset({"c", "k", "q"}),
    frozenset({"g", "gh"}),
)
CONFUSABLE_RHYMES = (
    frozenset({"ai", "ay", "ây", "ei"}),
    frozenset({"au", "ao", "âu"}),
    frozenset({"anh", "an", "ang", "ăn", "ăng"}),
    frozenset({"inh", "in", "ing"}),
    frozenset({"on", "ong", "ôn", "ông"}),
    frozenset({"un", "ung", "uôn", "uông"}),
    frozenset({"i", "y", "ia", "iê"}),
    frozenset({"o", "ô", "ơ"}),
    frozenset({"u", "ư"}),
)
VERDICT_CONFIRMED = "xác nhận"
VERDICT_POSSIBLE = "có thể"
VERDICT_IGNORED = "bỏ qua"
VERDICTS = (VERDICT_CONFIRMED, VERDICT_POSSIBLE, VERDICT_IGNORED)
# A phrase with a genuinely different rhyme/coda is never confirmed, but it
# may still be a plausible ASR variant, so it stays in the grey zone.
_RHYME_MISMATCH_CAP = 0.79


def _group_score(left, right, groups):
    if left == right:
        return 1.0
    for group in groups:
        if left in group and right in group:
            return 0.90
    ratio = _ratio(left, right)
    return ratio if ratio >= 0.75 else 0.55 * ratio


def _doubling_typo(left: str, right: str) -> bool:
    """True for one doubled character (``cap`` vs ``capp``), not a coda change."""
    if not left or not right:
        return False
    if len(left) == len(right) + 1:
        shorter, longer = right, left
    elif len(right) == len(left) + 1:
        shorter, longer = left, right
    else:
        return False
    for index in range(len(longer)):
        if longer[:index] + longer[index + 1 :] != shorter:
            continue
        if index == 0:
            return len(longer) > 1 and longer[0] == longer[1]
        if longer[index] == longer[index - 1]:
            return True
        return index + 1 < len(longer) and longer[index] == longer[index + 1]
    return False


def _in_group(left: str, right: str, groups) -> bool:
    return any(left in group and right in group for group in groups)


def _hard_syllable_mismatch(keyword_syllable: str, transcript_syllable: str) -> bool:
    """True when two syllables differ in a sound that is not confusable.

    Accent-only and tone-only differences (``co``/``cô``/``có``) and single
    doubled-character typos never count as hard.  A different coda or rhyme
    outside the confusable tables does (``gai`` vs ``gi``, ``co`` vs ``con``).
    """
    if not keyword_syllable or not transcript_syllable:
        return True
    if keyword_syllable.casefold() == transcript_syllable.casefold():
        return False
    left = strip_accents(keyword_syllable).casefold()
    right = strip_accents(transcript_syllable).casefold()
    if left == right or _doubling_typo(left, right):
        return False
    k_onset, k_rhyme, _k_tone = _decompose_syllable(keyword_syllable)
    t_onset, t_rhyme, _t_tone = _decompose_syllable(transcript_syllable)
    if k_rhyme and t_rhyme and k_onset == t_onset and k_rhyme == t_rhyme:
        return False
    # An empty rhyme on either side is never evidence of rhyme equality, and
    # both sides being empty with different onsets is a hard mismatch too.
    if not k_rhyme or not t_rhyme:
        return True
    # A different final/rhyme or coda is hard.  An initial difference alone
    # still scores low and can remain grey, but it cannot be a confirmed hit.
    return not (
        k_rhyme == t_rhyme
        or _in_group(k_rhyme, t_rhyme, CONFUSABLE_RHYMES)
    )


def _onset_mismatch(keyword_syllable: str, transcript_syllable: str) -> bool:
    """True for a non-confusable initial difference (capped to grey only).

    A shared rhyme is not enough for a short phrase such as ``cô gái`` to
    accept ``cô quái``; confusable onset groups (``t``/``th``, ``s``/``x``,
    ...) stay soft so ASR variants such as ``quốc tài`` still match.
    """
    if not keyword_syllable or not transcript_syllable:
        return False
    if keyword_syllable.casefold() == transcript_syllable.casefold():
        return False
    if strip_accents(keyword_syllable).casefold() == strip_accents(transcript_syllable).casefold():
        return False
    k_onset, k_rhyme, _k_tone = _decompose_syllable(keyword_syllable)
    t_onset, t_rhyme, _t_tone = _decompose_syllable(transcript_syllable)
    if not k_rhyme or not t_rhyme:
        return False
    if k_onset == t_onset:
        return False
    return not _in_group(k_onset, t_onset, CONFUSABLE_ONSETS)


def _phrase_hard_mismatch(keyword: str, window) -> bool:
    keyword_tokens = [token for token, _s, _e in _tokenize(keyword)]
    window_tokens = [
        token if isinstance(token, str) else token[0] for token in window
    ]
    if not keyword_tokens or len(keyword_tokens) != len(window_tokens):
        return False
    return any(
        _hard_syllable_mismatch(k, t)
        for k, t in zip(keyword_tokens, window_tokens)
    )


def _strict_short_match(keyword: str, matched_text: str) -> bool:
    """Short keywords require every aligned syllable to be a close sound."""
    keyword_tokens = [token for token, _s, _e in _tokenize(keyword)]
    matched_tokens = [token for token, _s, _e in _tokenize(matched_text)]
    if not keyword_tokens or len(keyword_tokens) != len(matched_tokens):
        return False
    return not any(
        _hard_syllable_mismatch(k, t)
        for k, t in zip(keyword_tokens, matched_tokens)
    )


def phonetic_syllable_score(keyword, transcript):
    if not keyword or not transcript:
        return 0.0
    if keyword.casefold() == transcript.casefold():
        return 1.0
    k_onset, k_rhyme, k_tone = _decompose_syllable(keyword)
    t_onset, t_rhyme, t_tone = _decompose_syllable(transcript)
    if k_onset == t_onset and k_rhyme == t_rhyme:
        return 0.93 if k_tone != t_tone else 1.0
    if (
        strip_accents(keyword).casefold() == strip_accents(transcript).casefold()
        and (strip_accents(keyword) == keyword or strip_accents(transcript) == transcript)
    ):
        return 0.90
    k_base = k_onset + k_rhyme
    t_base = t_onset + t_rhyme
    base_ratio = _ratio(k_base, t_base)
    onset = _group_score(k_onset, t_onset, CONFUSABLE_ONSETS)
    rhyme = _group_score(k_rhyme, t_rhyme, CONFUSABLE_RHYMES)
    score = 0.55 * base_ratio + 0.45 * onset * rhyme
    if k_tone != t_tone:
        score *= 0.96
    return max(0.0, min(1.0, score))


def phonetic_phrase_score(keyword, phrase):
    keyword_tokens = [token for token, _s, _e in _tokenize(keyword)]
    phrase_tokens = [token for token, _s, _e in _tokenize(phrase)]
    if not keyword_tokens or len(keyword_tokens) != len(phrase_tokens):
        return 0.0
    scores = [
        phonetic_syllable_score(k, t)
        for k, t in zip(keyword_tokens, phrase_tokens)
    ]
    mean = sum(scores) / float(len(scores))
    if _phrase_hard_mismatch(keyword, phrase_tokens):
        return min(mean, _RHYME_MISMATCH_CAP)
    return mean


@dataclass(frozen=True)
class KeywordSpec:
    text: str
    aliases: tuple[str, ...] = ()
    partial_syllables: int = 0
    partial_mode: str = "last_then_any"
    proper_name: bool = False
    threshold: float | None = None
    is_proper_name: bool = False

    @property
    def syllables(self):
        return [token for token, _s, _e in _tokenize(self.text)]

    def forms(self):
        values = []
        for value in (self.text, *self.aliases):
            clean = str(value).strip()
            if clean and clean not in values:
                values.append(clean)
        return tuple(values)


def _looks_like_proper_name(text):
    words = [word for word in re.split(r"\s+", str(text).strip()) if word]
    return len(words) >= 2 and any(word[:1].isupper() for word in words)


def _default_partial_syllables(text: str) -> int:
    """Partial matching depends only on syllable count, never capitalisation."""
    return 2 if len(_tokenize(text)) > 2 else 0


def make_keyword_spec(value, *, partial_syllables=None, proper_name=None):
    if isinstance(value, KeywordSpec):
        return value
    if isinstance(value, _Mapping):
        text = str(value.get("text") or value.get("keyword") or "").strip()
        aliases_value = value.get("aliases") or ()
        aliases = (
            tuple(
                part.strip()
                for part in re.split(r"[,;|]+", aliases_value)
                if part.strip()
            )
            if isinstance(aliases_value, str)
            else tuple(
                str(item).strip() for item in aliases_value if str(item).strip()
            )
        )
        if "partial_syllables" in value:
            partial = int(value.get("partial_syllables") or 0)
        elif "partial" in value:
            partial = int(value.get("partial") or 0)
        else:
            partial = _default_partial_syllables(text)
        proper = bool(value.get("proper_name", value.get("is_proper_name", False)))
        threshold_value = value.get("threshold")
        return KeywordSpec(
            text=text,
            aliases=aliases,
            partial_syllables=max(0, partial),
            partial_mode=str(value.get("partial_mode") or "last_then_any"),
            proper_name=proper,
            threshold=float(threshold_value) if threshold_value is not None else None,
            is_proper_name=proper,
        )
    text = str(value).strip()
    proper = _looks_like_proper_name(text) if proper_name is None else bool(proper_name)
    partial = (
        _default_partial_syllables(text)
        if partial_syllables is None
        else max(0, int(partial_syllables))
    )
    return KeywordSpec(
        text=text,
        partial_syllables=partial,
        proper_name=proper,
        is_proper_name=proper,
    )


_ALIAS_OPTION_RE = re.compile(
    r"^(?:alias|aliases|bí\s*danh|bi\s*danh)\s*[:=]\s*(.+)$", re.IGNORECASE
)
_PARTIAL_OPTION_RE = re.compile(
    r"^(?:partial|partial[_-]?syllables|syllables)\s*[:=]\s*(\d+)$",
    re.IGNORECASE,
)


def parse_keyword_specs(text, *, partial_syllables=None):
    """Parse the GUI keyword box into :class:`KeywordSpec` objects.

    The plain-text syntax stays backwards compatible: a line (or comma /
    semicolon separated list) without ``|`` produces exactly the same specs as
    :func:`parse_keywords` plus :func:`make_keyword_spec`.  A line containing
    ``|`` is one keyword with options::

        Cao Minh Quốc Thái | alias: anh Tèo; Thái | partial=2

    ``alias:``/``aliases:`` accepts several values separated by ``;`` or ``,``;
    ``partial=N`` sets the number of adjacent syllables that may match.
    Unknown options are ignored, so a typo cannot silently become a keyword or
    abort capture.  Only the canonical text and alias values are returned in
    the specs; the option syntax itself is never part of a keyword.
    """
    if text is None:
        return []
    if isinstance(text, str):
        items = re.split(r"[\n\r]+", text)
    else:
        items = list(text)

    specs: list[KeywordSpec] = []
    seen: set[str] = set()

    def add(spec: KeywordSpec) -> None:
        if not spec.text:
            return
        key = normalize(spec.text)
        if not key or key in seen:
            return
        seen.add(key)
        specs.append(spec)

    def add_pipe_line(line: str) -> None:
        parts = [part.strip() for part in line.split("|")]
        canonical = parts[0].strip()
        if not canonical:
            return
        aliases: list[str] = []
        partial = None
        for part in parts[1:]:
            alias_match = _ALIAS_OPTION_RE.match(part)
            if alias_match:
                for value in re.split(r"[;,]+", alias_match.group(1)):
                    clean = value.strip()
                    if clean and clean not in aliases:
                        aliases.append(clean)
                continue
            partial_match = _PARTIAL_OPTION_RE.match(part)
            if partial_match:
                partial = max(0, int(partial_match.group(1)))
        base = make_keyword_spec(
            canonical, partial_syllables=partial, proper_name=None
        )
        if aliases:
            base = KeywordSpec(
                text=base.text,
                aliases=tuple(aliases),
                partial_syllables=base.partial_syllables,
                partial_mode=base.partial_mode,
                proper_name=base.proper_name,
                threshold=base.threshold,
                is_proper_name=base.is_proper_name,
            )
        add(base)

    for item in items:
        if isinstance(item, KeywordSpec):
            add(item)
            continue
        if not isinstance(item, str):
            add(make_keyword_spec(item, partial_syllables=partial_syllables))
            continue
        if "|" in item:
            add_pipe_line(item)
            continue
        for plain in parse_keywords(item):
            add(make_keyword_spec(plain, partial_syllables=partial_syllables))
    return specs


def keyword_texts(specs, *, include_aliases: bool = True) -> list[str]:
    """Return canonical keyword/alias text only (never option syntax)."""
    values: list[str] = []
    for spec in specs:
        forms = spec.forms() if include_aliases else (spec.text,)
        for form in forms:
            clean = str(form).strip()
            if clean and clean not in values:
                values.append(clean)
    return values


def _runs_for_partial(size, width, mode="last_then_any"):
    if width <= 0 or size <= width:
        return []
    runs = []
    last = (size - width, size)
    if mode in {"last", "last_then_any", "last_or_any"}:
        runs.append(last)
    if mode != "last":
        for start in range(0, size - width + 1):
            run = (start, start + width)
            if run != last:
                runs.append(run)
    return runs


def _enhanced_windows(
    spec, transcript, threshold, *, keyword_label=None, preferred_threshold=None
):
    text_tokens = _tokenize(transcript)
    if not text_tokens:
        return []
    candidates = []
    for form in spec.forms():
        keyword_tokens = [token for token, _s, _e in _tokenize(form)]
        size = len(keyword_tokens)
        if size == 0:
            continue
        if len(text_tokens) >= size:
            for index in range(0, len(text_tokens) - size + 1):
                window = text_tokens[index : index + size]
                score = phonetic_phrase_score(
                    form, " ".join(token for token, _s, _e in window)
                )
                if score + 1e-12 < threshold:
                    continue
                start = window[0][1]
                end = window[-1][2]
                candidates.append(
                    (
                        (start, 0, -score),
                        KeywordMatch(
                            keyword=keyword_label or spec.text,
                            similarity=round(score, 6),
                            text=transcript,
                            window=" ".join(normalize(token) for token, _s, _e in window),
                            start=start,
                            end=end,
                            matched_text=transcript[start:end],
                            matched_alias=form,
                        ),
                    )
                )
        width = max(0, int(spec.partial_syllables or 0))
        if width and size > width:
            for run_index, (run_start, run_end) in enumerate(
                _runs_for_partial(size, width, spec.partial_mode)
            ):
                run_tokens = keyword_tokens[run_start:run_end]
                for index in range(0, len(text_tokens) - width + 1):
                    window = text_tokens[index : index + width]
                    score = phonetic_phrase_score(
                        " ".join(run_tokens),
                        " ".join(token for token, _s, _e in window),
                    )
                    # A partial run is not evidence for a phrase whose full
                    # alignment is contradicted by a hard rhyme/coda mismatch.
                    if index + size <= len(text_tokens):
                        full_window = text_tokens[index : index + size]
                        if _phrase_hard_mismatch(form, full_window):
                            score = min(score, _RHYME_MISMATCH_CAP)
                    if score + 1e-12 < threshold:
                        continue
                    start = window[0][1]
                    end = window[-1][2]
                    candidates.append(
                        (
                            (start, 1 if run_index == 0 else 2, -score),
                            KeywordMatch(
                                keyword=keyword_label or spec.text,
                                similarity=round(score, 6),
                                text=transcript,
                                window=" ".join(
                                    normalize(token) for token, _s, _e in window
                                ),
                                start=start,
                                end=end,
                                matched_text=transcript[start:end],
                                match_type=(
                                    "partial_last" if run_index == 0 else "partial_any"
                                ),
                                matched_alias=form,
                                run_syllables=" ".join(run_tokens),
                            ),
                        )
                    )
    # Candidates above the matcher threshold outrank grey-zone candidates;
    # among them a full phrase outranks a fragment, then the best score wins.
    # This keeps a weak grey full window from shadowing a real partial hit.
    preferred = threshold if preferred_threshold is None else float(preferred_threshold)

    def _rank(item):
        match = item[1]
        above = 0 if match.similarity + 1e-12 >= preferred else 1
        return (above, item[0][1], -match.similarity, match.start)

    candidates.sort(key=_rank)
    selected = []
    occupied = []
    for _key, match in candidates:
        if any(
            match.start < end and start < match.end
            for start, end in occupied
        ):
            continue
        selected.append(match)
        occupied.append((match.start, match.end))
    selected.sort(key=lambda match: match.start)
    return selected


@dataclass(frozen=True)
class KeywordMatch:
    keyword: str
    similarity: float
    text: str
    window: str = ""
    start: int = -1
    end: int = -1
    matched_text: str = ""
    match_type: str = "full"
    matched_alias: str = ""
    run_syllables: str = ""
    level: str = ""
    sources: dict = _field(default_factory=dict)

    @property
    def percent(self):
        return round(self.similarity * 100.0, 1)

    @property
    def verdict(self):
        return self.level


@dataclass(frozen=True)
class MatchDecision:
    keyword: str
    level: str
    score: float
    sources: dict
    match: KeywordMatch | None = None

    @property
    def confirmed(self):
        return self.level == VERDICT_CONFIRMED

    def as_row(self):
        return {
            "keyword": self.keyword,
            "level": self.level,
            "score": self.score,
            "sources": dict(self.sources),
            "matched_text": self.match.matched_text if self.match else "",
        }


def verdict_for(score, *, confirm_threshold=0.85, possible_threshold=0.60):
    if score + 1e-12 >= confirm_threshold:
        return VERDICT_CONFIRMED
    if score + 1e-12 >= possible_threshold:
        return VERDICT_POSSIBLE
    return VERDICT_IGNORED


class KeywordMatcher:
    def __init__(
        self,
        keywords=None,
        threshold=DEFAULT_THRESHOLD,
        *,
        specs=None,
        partial_syllables=None,
        confirm_threshold=0.85,
        possible_threshold=0.60,
        source_weights=None,
    ):
        self._keywords = []
        self._specs = []
        self._threshold = DEFAULT_THRESHOLD
        self._partial_syllables = partial_syllables
        self.confirm_threshold = float(confirm_threshold)
        self.possible_threshold = float(possible_threshold)
        self.source_weights = dict(source_weights or {"local": 1.0})
        self.set_threshold(threshold)
        self.set_keywords(keywords, specs=specs)

    @property
    def keywords(self):
        return list(self._keywords)

    @property
    def specs(self):
        return list(self._specs)

    @property
    def threshold(self):
        return self._threshold

    def set_keywords(self, keywords, *, specs=None):
        values = []
        if specs:
            values.extend(specs)
        elif isinstance(keywords, str):
            values.extend(parse_keywords(keywords))
        elif keywords is not None:
            values.extend(keywords)
        built = []
        seen = set()
        for value in values:
            spec = make_keyword_spec(value, partial_syllables=self._partial_syllables)
            if not spec.text:
                continue
            key = normalize(spec.text)
            if key in seen:
                continue
            seen.add(key)
            built.append(spec)
        self._specs = built
        self._keywords = [spec.text for spec in built]

    def set_threshold(self, threshold):
        value = float(threshold)
        if 0.0 < value <= 1.0:
            self._threshold = value
        elif value > 1.0:
            self._threshold = min(value / 100.0, 1.0)
        else:
            raise ValueError("threshold must be in (0, 1] or (0, 100]")

    def _effective_threshold(self, keyword):
        if len(_tokenize(keyword)) <= 1:
            return max(self._threshold, SINGLE_SYLLABLE_THRESHOLD)
        return self._threshold

    def _threshold_for_spec(self, spec):
        if spec.threshold is not None:
            return max(self._threshold, float(spec.threshold))
        return self._effective_threshold(spec.text)

    def _is_enhanced(self, spec):
        return bool(spec.aliases or spec.partial_syllables or spec.proper_name)

    def _matches_for_spec(self, spec, transcript, *, floor=None):
        threshold = self._threshold_for_spec(spec)
        gate = threshold if floor is None else min(threshold, float(floor))
        if self._is_enhanced(spec):
            matches = _enhanced_windows(
                spec,
                transcript,
                gate,
                keyword_label=spec.text,
                preferred_threshold=threshold,
            )
        else:
            matches = [
                KeywordMatch(
                    keyword=spec.text,
                    similarity=round(score, 6),
                    text=transcript,
                    window=window,
                    start=start,
                    end=end,
                    matched_text=original,
                )
                for score, window, start, end, original in _all_windows(
                    spec.text, transcript, gate
                )
            ]
        if (
            len(_tokenize(spec.text)) <= 2
            and not spec.aliases
            and int(spec.partial_syllables or 0) <= 0
        ):
            matches = [
                match
                for match in matches
                if _strict_short_match(spec.text, match.matched_text)
            ]
        return matches

    def match_keyword(self, keyword, transcript):
        matches = self._matches_for_spec(
            make_keyword_spec(keyword, partial_syllables=self._partial_syllables),
            transcript,
        )
        return (
            max(matches, key=lambda item: (item.similarity, -item.start))
            if matches
            else None
        )

    def find_matches(self, transcript, *, floor=None):
        results = []
        for spec in self._specs:
            results.extend(self._matches_for_spec(spec, transcript, floor=floor))
        return results

    def find_matches_across(self, texts, *, separator=" ", floor=None):
        return self.find_matches(
            separator.join(str(text) for text in texts if str(text).strip()),
            floor=floor,
        )

    def best_match(self, transcript, *, floor=None):
        matches = self.find_matches(transcript, floor=floor)
        return max(matches, key=lambda item: item.similarity) if matches else None

    def match_rows(
        self,
        transcript,
        source_scores=None,
        *,
        confirm_threshold=None,
        possible_threshold=None,
        source_weights=None,
        candidate_floor=None,
    ):
        confirm = (
            self.confirm_threshold
            if confirm_threshold is None
            else float(confirm_threshold)
        )
        possible = (
            self.possible_threshold
            if possible_threshold is None
            else float(possible_threshold)
        )
        weights = dict(self.source_weights)
        if source_weights:
            weights.update({k: float(v) for k, v in source_weights.items()})
        floor = float(possible if candidate_floor is None else candidate_floor)
        rows = []
        matches_by_keyword = {}
        for match in self.find_matches(transcript, floor=floor):
            existing = matches_by_keyword.get(match.keyword)
            if existing is None or match.similarity > existing.similarity:
                matches_by_keyword[match.keyword] = match
        for spec in self._specs:
            best = matches_by_keyword.get(spec.text)
            sources = {"local": round(best.similarity if best else 0.0, 6)}
            for source, value in (source_scores or {}).items():
                candidate = (
                    value.get(spec.text) if isinstance(value, _Mapping) else value
                )
                if candidate is None:
                    continue
                try:
                    sources[str(source)] = round(float(candidate), 6)
                except (TypeError, ValueError):
                    continue
            numerator = 0.0
            denominator = 0.0
            for source, score in sources.items():
                weight = max(0.0, float(weights.get(source, 1.0)))
                numerator += weight * score
                denominator += weight
            fused = numerator / denominator if denominator else 0.0
            rows.append(
                MatchDecision(
                    keyword=spec.text,
                    level=verdict_for(
                        fused,
                        confirm_threshold=confirm,
                        possible_threshold=possible,
                    ),
                    score=round(fused, 6),
                    sources=sources,
                    match=best,
                )
            )
        return rows


__all__ = [
    "CONFUSABLE_ONSETS",
    "CONFUSABLE_RHYMES",
    "DEFAULT_THRESHOLD",
    "SINGLE_SYLLABLE_THRESHOLD",
    "VERDICT_CONFIRMED",
    "VERDICT_IGNORED",
    "VERDICT_POSSIBLE",
    "VERDICTS",
    "KeywordMatch",
    "KeywordMatcher",
    "KeywordSpec",
    "MatchDecision",
    "keyword_texts",
    "make_keyword_spec",
    "normalize",
    "parse_keywords",
    "parse_keyword_specs",
    "phonetic_phrase_score",
    "phonetic_syllable_score",
    "strip_accents",
    "syllable_score",
    "verdict_for",
    "window_similarity",
]
