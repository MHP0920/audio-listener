"""Multi-hypothesis / confusion-network keyword matching (Mission E, item 2).

Substitution costs for syllable *onset*, *rhyme* and *tone* are learned from
TUNE-split ASR output by :func:`learn_confusion_costs` and persisted as JSON.
No hand-written Vietnamese confusion table is used here.  When the persisted
file is missing a uniform (cost 1.0 for any differing component) fallback is
used and reported.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .matcher import (
    DEFAULT_THRESHOLD,
    KeywordSpec,
    _decompose_syllable,
    _tokenize,
    make_keyword_spec,
    normalize,
    parse_keyword_specs,
    parse_keywords,
    strip_accents,
)

logger = logging.getLogger(__name__)

COMPONENTS = ("onset", "rhyme", "tone")
COMPONENT_WEIGHTS = {"onset": 0.45, "rhyme": 0.45, "tone": 0.10}
RHYME_MISMATCH_CAP = 0.79
DEFAULT_COSTS_PATH = (
    Path(__file__).resolve().parents[1]
    / "eval"
    / "mission_e"
    / "results"
    / "learned_costs.json"
)


@dataclass(frozen=True)
class ConfusionCosts:
    """Learned (or uniform fallback) substitution costs per component."""

    costs: Mapping[str, Mapping[str, Mapping[str, float]]] = field(default_factory=dict)
    counts: Mapping[str, Mapping[str, Mapping[str, int]]] = field(default_factory=dict)
    learned: bool = False
    source_path: str = ""
    metadata: Mapping[str, object] = field(default_factory=dict)

    def component_cost(self, component: str, left: str, right: str) -> float:
        if left == right:
            return 0.0
        table = self.costs.get(component, {})
        return float(table.get(left, {}).get(right, 1.0))

    def syllable_cost(self, keyword_syllable: str, heard_syllable: str) -> tuple[float, dict[str, float]]:
        if not keyword_syllable or not heard_syllable:
            return 1.0, {name: 1.0 for name in COMPONENTS}
        if keyword_syllable.casefold() == heard_syllable.casefold():
            return 0.0, {name: 0.0 for name in COMPONENTS}
        if strip_accents(keyword_syllable).casefold() == strip_accents(heard_syllable).casefold():
            return 0.10, {name: 0.10 for name in COMPONENTS}
        k_on, k_rh, k_tone = _decompose_syllable(keyword_syllable)
        t_on, t_rh, t_tone = _decompose_syllable(heard_syllable)
        parts = {
            "onset": self.component_cost("onset", k_on, t_on),
            "rhyme": self.component_cost("rhyme", k_rh, t_rh),
            "tone": self.component_cost("tone", k_tone, t_tone),
        }
        total = sum(COMPONENT_WEIGHTS[name] * parts[name] for name in COMPONENTS)
        return min(1.0, max(0.0, total)), parts

    def syllable_similarity(self, keyword_syllable: str, heard_syllable: str) -> tuple[float, dict[str, float]]:
        cost, parts = self.syllable_cost(keyword_syllable, heard_syllable)
        if parts.get("rhyme", 0.0) >= 0.90 and cost > 0.0:
            price = 1.0 - cost
            return min(price, RHYME_MISMATCH_CAP), parts
        return max(0.0, 1.0 - cost), parts

    def to_dict(self) -> dict[str, object]:
        return {
            "version": 1,
            "learned": bool(self.learned),
            "source": self.metadata.get("source", ""),
            "metadata": dict(self.metadata),
            "components": list(COMPONENTS),
            "component_weights": dict(COMPONENT_WEIGHTS),
            "counts": self.counts,
            "costs": self.costs,
        }

    def save(self, path: str | os.PathLike[str]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return target


def uniform_costs() -> ConfusionCosts:
    """Fallback used only when no learned cost file is available."""
    return ConfusionCosts(costs={}, counts={}, learned=False, metadata={"fallback": "uniform"})


def _pair_from_item(item) -> tuple[str, str]:
    if isinstance(item, Mapping):
        reference = item.get("reference", item.get("ref", item.get("truth", "")))
        hypothesis = item.get("hypothesis", item.get("hyp", item.get("text", "")))
        return str(reference or ""), str(hypothesis or "")
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        return str(item[0] if item[0] is not None else ""), str(item[1] if item[1] is not None else "")
    raise ValueError(f"Expected (reference, hypothesis) pair, got {type(item).__name__}")


def learn_confusion_costs(
    pairs: Iterable,
    output_path: str | os.PathLike[str] | None = None,
    *,
    smoothing: float = 0.5,
    source: str = "tune",
) -> ConfusionCosts:
    """Learn onset/rhyme/tone substitution costs from reference/hypothesis pairs."""
    counts: dict[str, dict[str, dict[str, int]]] = {name: {} for name in COMPONENTS}
    n_pairs = 0
    n_substitutions = 0
    for raw in pairs:
        reference, hypothesis = _pair_from_item(raw)
        ref_tokens = [token.casefold() for token, _s, _e in _tokenize(reference)]
        hyp_tokens = [token.casefold() for token, _s, _e in _tokenize(hypothesis)]
        if not ref_tokens or not hyp_tokens:
            continue
        n_pairs += 1
        matcher = SequenceMatcher(a=ref_tokens, b=hyp_tokens, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "replace":
                continue
            for ref_token, hyp_token in zip(ref_tokens[i1:i2], hyp_tokens[j1:j2]):
                if ref_token == hyp_token:
                    continue
                n_substitutions += 1
                k_on, k_rh, k_tone = _decompose_syllable(ref_token)
                t_on, t_rh, t_tone = _decompose_syllable(hyp_token)
                for component, left, right in (
                    ("onset", k_on, t_on),
                    ("rhyme", k_rh, t_rh),
                    ("tone", k_tone, t_tone),
                ):
                    if left == right:
                        continue
                    counts[component].setdefault(left, {})
                    counts[component][left][right] = counts[component][left].get(right, 0) + 1

    costs: dict[str, dict[str, dict[str, float]]] = {name: {} for name in COMPONENTS}
    alpha = max(0.0, float(smoothing))
    for component in COMPONENTS:
        for left, targets in counts[component].items():
            total = sum(targets.values())
            vocabulary = max(2, len(targets) + 1)
            denominator = total + alpha * vocabulary
            for right, count in targets.items():
                probability = (count + alpha) / denominator if denominator else 0.0
                costs[component].setdefault(left, {})[right] = round(
                    max(0.0, min(1.0, 1.0 - probability)), 6
                )

    metadata = {
        "source": source,
        "pairs": n_pairs,
        "substitutions": n_substitutions,
        "smoothing": alpha,
        "note": "Costs learned from TUNE-split ASR output; no hand-written table.",
    }
    learned = ConfusionCosts(
        costs=costs,
        counts=counts,
        learned=n_pairs > 0,
        source_path=str(output_path) if output_path is not None else "",
        metadata=metadata,
    )
    if output_path is not None:
        learned.save(output_path)
    return learned


def load_confusion_costs(
    path: str | os.PathLike[str] | None = None,
    *,
    search: bool = True,
) -> ConfusionCosts:
    """Load learned costs, falling back to uniform costs when absent."""
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    if search and path is None:
        env_path = os.environ.get("AUDIO_WHISPER_CONFUSION_COSTS")
        if env_path:
            candidates.append(Path(env_path))
        candidates.append(DEFAULT_COSTS_PATH)
        candidates.append(Path.cwd() / "eval" / "mission_e" / "results" / "learned_costs.json")
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("could not read learned confusion costs %s: %s", candidate, exc)
            continue
        return ConfusionCosts(
            costs=payload.get("costs") or {},
            counts=payload.get("counts") or {},
            learned=bool(payload.get("learned")),
            source_path=str(candidate),
            metadata=payload.get("metadata") or {},
        )
    logger.info("learned confusion costs missing; using uniform fallback costs")
    return uniform_costs()


@dataclass
class ConfusionSlot:
    candidates: dict[str, float] = field(default_factory=dict)

    def add(self, token: str, weight: float = 1.0) -> None:
        clean = str(token)
        if not clean:
            return
        self.candidates[clean] = self.candidates.get(clean, 0.0) + max(0.0, float(weight))

    def best_token(self) -> str:
        if not self.candidates:
            return ""
        return max(self.candidates.items(), key=lambda item: (item[1], item[0]))[0]


@dataclass
class ConfusionNetwork:
    slots: list[ConfusionSlot] = field(default_factory=list)
    hypotheses: list[str] = field(default_factory=list)


def _tokens(text: str) -> list[str]:
    return [token for token, _s, _e in _tokenize(str(text or ""))]


def build_confusion_network(
    hypotheses: Iterable[str | tuple[str, float] | Mapping[str, object]],
) -> ConfusionNetwork:
    """Fuse 2-3 ASR hypotheses into a word confusion network."""
    parsed: list[tuple[str, float]] = []
    for item in hypotheses or ():
        if isinstance(item, Mapping):
            text = str(item.get("text", item.get("hypothesis", "")) or "")
            weight = float(item.get("weight", 1.0) or 1.0)
        elif isinstance(item, (tuple, list)) and len(item) >= 2 and isinstance(item[1], (int, float)):
            text = str(item[0] or "")
            weight = float(item[1])
        else:
            text = str(item or "")
            weight = 1.0
        tokens = _tokens(text)
        if tokens:
            parsed.append((" ".join(tokens), max(0.0, weight)))
    if not parsed:
        return ConfusionNetwork()
    parsed.sort(key=lambda pair: -pair[1])
    backbone = _tokens(parsed[0][0])
    columns: list[list[str | None]] = [[token] for token in backbone]
    for text, _weight in parsed[1:]:
        tokens = _tokens(text)
        columns = _align_to_backbone_columns(
            [col[0] if col else "" for col in columns], tokens, columns
        )
    weights = [weight for _text, weight in parsed]
    slots: list[ConfusionSlot] = []
    for column in columns:
        slot = ConfusionSlot()
        for hyp_index, token in enumerate(column):
            if token:
                slot.add(token, weights[hyp_index] if hyp_index < len(weights) else 1.0)
        if slot.candidates:
            slots.append(slot)
    return ConfusionNetwork(slots=slots, hypotheses=[text for text, _w in parsed])


def _align_to_backbone_columns(
    backbone: Sequence[str],
    tokens: Sequence[str],
    columns: list[list[str | None]],
) -> list[list[str | None]]:
    """Align *tokens* to existing columns and widen each column to all hyps."""
    n, m = len(backbone), len(tokens)
    gap = 1.0
    cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i * gap
    for j in range(1, m + 1):
        cost[0][j] = j * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = normalize(backbone[i - 1]) == normalize(tokens[j - 1])
            cost[i][j] = min(
                cost[i - 1][j - 1] + (0.0 if same else 0.25),
                cost[i - 1][j] + gap,
                cost[i][j - 1] + gap,
            )
    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and abs(
            cost[i][j] - (cost[i - 1][j - 1] + (0.0 if normalize(backbone[i - 1]) == normalize(tokens[j - 1]) else 0.25))
        ) < 1e-9:
            ops.append(("diag", i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and abs(cost[i][j] - (cost[i - 1][j] + gap)) < 1e-9:
            ops.append(("up", i - 1, None))
            i -= 1
        else:
            ops.append(("left", None, j - 1))
            j -= 1
    new_columns: list[list[str | None]] = []
    hyp_count = len(columns[0]) if columns else 0
    for op, bi, ti in reversed(ops):
        if op == "diag":
            new_columns.append(list(columns[bi]) + [tokens[ti]])
        elif op == "up":
            new_columns.append(list(columns[bi]) + [None])
        else:
            new_columns.append([None] * hyp_count + [tokens[ti]])
    return new_columns


@dataclass(frozen=True)
class MultiHypothesisMatch:
    keyword: str
    similarity: float
    matched_text: str
    window: str
    start: int
    end: int
    match_type: str = "full"
    hypothesis_indices: tuple[int, ...] = ()


class MultiHypothesisMatcher:
    """Match keywords against a confusion network built from n-best text."""

    def __init__(
        self,
        keywords: str | Iterable[str] | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        *,
        specs: Iterable[KeywordSpec] | None = None,
        costs_path: str | os.PathLike[str] | None = None,
        costs: ConfusionCosts | None = None,
    ) -> None:
        self.threshold = float(threshold)
        if specs is not None:
            self.specs = [make_keyword_spec(spec) for spec in specs]
        elif isinstance(keywords, str):
            parsed = parse_keyword_specs(keywords)
            self.specs = parsed or [make_keyword_spec(text) for text in parse_keywords(keywords)]
        elif keywords:
            self.specs = [make_keyword_spec(item) for item in keywords]
        else:
            self.specs = []
        self.costs = costs if costs is not None else load_confusion_costs(costs_path)
        self.keywords = [spec.text for spec in self.specs]

    def _best_score(self, keyword_syllables: Sequence[str], heard: Sequence[str]) -> tuple[float, dict[int, str]]:
        if len(keyword_syllables) != len(heard):
            return 0.0, {}
        total = 0.0
        hard_rhyme = False
        for keyword_syllable, heard_syllable in zip(keyword_syllables, heard):
            similarity, parts = self.costs.syllable_similarity(keyword_syllable, heard_syllable)
            total += similarity
            if parts.get("rhyme", 0.0) >= 0.90 and similarity <= RHYME_MISMATCH_CAP and keyword_syllable.casefold() != heard_syllable.casefold():
                hard_rhyme = True
        mean = total / float(len(keyword_syllables))
        if hard_rhyme:
            mean = min(mean, RHYME_MISMATCH_CAP)
        return mean, {}

    @staticmethod
    def _strict_short_ok(keyword_tokens: Sequence[str], heard: Sequence[str]) -> bool:
        if len(keyword_tokens) != len(heard):
            return False
        for keyword_syllable, heard_syllable in zip(keyword_tokens, heard):
            if keyword_syllable.casefold() == heard_syllable.casefold():
                continue
            if strip_accents(keyword_syllable).casefold() == strip_accents(heard_syllable).casefold():
                continue
            k_on, k_rh, _k_tone = _decompose_syllable(keyword_syllable)
            t_on, t_rh, _t_tone = _decompose_syllable(heard_syllable)
            if k_on != t_on or k_rh != t_rh:
                return False
        return True

    def _match_form(self, spec: KeywordSpec, form: str, network: ConfusionNetwork) -> list[MultiHypothesisMatch]:
        keyword_tokens = _tokens(form)
        size = len(keyword_tokens)
        if not keyword_tokens or not network.slots:
            return []
        strict_short = size <= 2 and not spec.aliases
        results: list[MultiHypothesisMatch] = []
        if len(network.slots) >= size:
            best_for_start: list[tuple[float, list[str], list[int], int, int]] = []
            for start_index in range(0, len(network.slots) - size + 1):
                window_slots = network.slots[start_index : start_index + size]
                chosen: list[str] = []
                chosen_hyps: list[int] = []
                for keyword_syllable, slot in zip(keyword_tokens, window_slots):
                    best_candidate = ""
                    best_score = -1.0
                    for candidate in slot.candidates:
                        sim, _parts = self.costs.syllable_similarity(keyword_syllable, candidate)
                        if sim > best_score:
                            best_score = sim
                            best_candidate = candidate
                    chosen.append(best_candidate)
                    chosen_hyps.append(0)
                score, _ = self._best_score(keyword_tokens, chosen)
                if strict_short and not self._strict_short_ok(keyword_tokens, chosen):
                    score = 0.0
                if score + 1e-12 >= self.threshold:
                    best_for_start.append(
                        (score, chosen, chosen_hyps, start_index, start_index + size)
                    )
            occupied_end = -1
            for score, chosen, hyps, start_index, end_index in sorted(best_for_start, key=lambda item: (item[3], -item[0])):
                if start_index < occupied_end:
                    continue
                results.append(
                    MultiHypothesisMatch(
                        keyword=spec.text,
                        similarity=round(score, 6),
                        matched_text=" ".join(chosen),
                        window=" ".join(normalize(token) for token in chosen),
                        start=start_index,
                        end=end_index,
                        match_type="full",
                        hypothesis_indices=tuple(hyps),
                    )
                )
                occupied_end = end_index
        width = max(0, int(spec.partial_syllables or 0))
        if width and size > width:
            runs = []
            last_start = size - width
            if spec.partial_mode not in {"any"}:
                runs.append(last_start)
            if spec.partial_mode != "last":
                runs.extend(i for i in range(0, size - width + 1) if i != last_start)
            for run_index, run_start in enumerate(runs):
                run_tokens = keyword_tokens[run_start : run_start + width]
                for start_index in range(0, len(network.slots) - width + 1):
                    window_slots = network.slots[start_index : start_index + width]
                    chosen = []
                    for keyword_syllable, slot in zip(run_tokens, window_slots):
                        best_candidate = max(
                            slot.candidates,
                            key=lambda candidate: self.costs.syllable_similarity(keyword_syllable, candidate)[0],
                        )
                        chosen.append(best_candidate)
                    score, _ = self._best_score(run_tokens, chosen)
                    if score + 1e-12 < self.threshold:
                        continue
                    results.append(
                        MultiHypothesisMatch(
                            keyword=spec.text,
                            similarity=round(score, 6),
                            matched_text=" ".join(chosen),
                            window=" ".join(normalize(token) for token in chosen),
                            start=start_index,
                            end=start_index + width,
                            match_type="partial_last" if run_index == 0 else "partial_any",
                            hypothesis_indices=tuple([0] * width),
                        )
                    )
        ranked = sorted(results, key=lambda match: (0 if match.match_type == "full" else 1, -match.similarity, match.start))
        selected: list[MultiHypothesisMatch] = []
        occupied: list[tuple[int, int]] = []
        for match in ranked:
            if any(match.start < end and start < match.end for start, end in occupied):
                continue
            selected.append(match)
            occupied.append((match.start, match.end))
        selected.sort(key=lambda match: match.start)
        return selected

    def find_matches(
        self,
        hypotheses: str | Iterable,
        *,
        threshold: float | None = None,
    ) -> list[MultiHypothesisMatch]:
        if isinstance(hypotheses, str):
            hypotheses = [hypotheses]
        network = build_confusion_network(hypotheses)
        if threshold is not None:
            previous = self.threshold
            self.threshold = float(threshold)
            try:
                return self._find_all(network)
            finally:
                self.threshold = previous
        return self._find_all(network)

    def _find_all(self, network: ConfusionNetwork) -> list[MultiHypothesisMatch]:
        results: list[MultiHypothesisMatch] = []
        for spec in self.specs:
            best_by_form = []
            for form in spec.forms():
                matches = self._match_form(spec, form, network)
                if matches:
                    best_by_form.append(matches)
            flattened = [match for group in best_by_form for match in group]
            best_per_start: dict[int, MultiHypothesisMatch] = {}
            for match in flattened:
                existing = best_per_start.get(match.start)
                if existing is None or match.similarity > existing.similarity:
                    best_per_start[match.start] = match
            results.extend(sorted(best_per_start.values(), key=lambda item: item.start))
        return results

    def match_hypotheses(self, hypotheses, *, threshold: float | None = None):
        return self.find_matches(hypotheses, threshold=threshold)

    def best_match(self, hypotheses, *, threshold: float | None = None):
        matches = self.find_matches(hypotheses, threshold=threshold)
        return max(matches, key=lambda item: item.similarity) if matches else None

    def match_rows(self, hypotheses) -> list[dict[str, object]]:
        matches = self.find_matches(hypotheses)
        best_by_keyword: dict[str, MultiHypothesisMatch] = {}
        for match in matches:
            existing = best_by_keyword.get(match.keyword)
            if existing is None or match.similarity > existing.similarity:
                best_by_keyword[match.keyword] = match
        rows = []
        for spec in self.specs:
            best = best_by_keyword.get(spec.text)
            rows.append(
                {
                    "keyword": spec.text,
                    "similarity": best.similarity if best else 0.0,
                    "matched_text": best.matched_text if best else "",
                    "window": best.window if best else "",
                    "match_type": best.match_type if best else "",
                }
            )
        return rows


__all__ = [
    "COMPONENTS",
    "COMPONENT_WEIGHTS",
    "ConfusionCosts",
    "ConfusionNetwork",
    "ConfusionSlot",
    "DEFAULT_COSTS_PATH",
    "MultiHypothesisMatch",
    "MultiHypothesisMatcher",
    "build_confusion_network",
    "learn_confusion_costs",
    "load_confusion_costs",
    "uniform_costs",
]
