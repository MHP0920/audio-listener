"""Score calibration and three-level thresholds (Mission E, item 5).

Fits a probability mapping (Platt logistic or isotonic regression) on TUNE
scores only, then chooses thresholds for target precision for the three levels
``xác nhận`` / ``có thể`` / ``bỏ qua``.  All functions are dependency-free
(standard library only) and deterministic.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

VERDICT_CONFIRMED = "xác nhận"
VERDICT_POSSIBLE = "có thể"
VERDICT_IGNORED = "bỏ qua"
VERDICTS = (VERDICT_CONFIRMED, VERDICT_POSSIBLE, VERDICT_IGNORED)
# Single source of truth for the three-level thresholds (calibrated probability
# space by default).  Callers such as cascade.py import these constants instead
# of re-declaring the level names or numeric defaults.
DEFAULT_CONFIRMED_THRESHOLD = 0.95
DEFAULT_POSSIBLE_THRESHOLD = 0.80
DEFAULT_LEVEL_THRESHOLDS = {
    VERDICT_CONFIRMED: DEFAULT_CONFIRMED_THRESHOLD,
    VERDICT_POSSIBLE: DEFAULT_POSSIBLE_THRESHOLD,
}
DEFAULT_TARGET_PRECISION = {VERDICT_CONFIRMED: 0.95, VERDICT_POSSIBLE: 0.80}


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-min(value, 700.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -700.0))
    return z / (1.0 + z)


@dataclass
class PlattCalibrator:
    a: float = 1.0
    b: float = 0.0

    def predict_proba(self, scores: Iterable[float] | float) -> list[float] | float:
        if isinstance(scores, (int, float)):
            return _sigmoid(self.a * float(scores) + self.b)
        return [_sigmoid(self.a * float(score) + self.b) for score in scores]

    def to_dict(self) -> dict[str, object]:
        return {"kind": "platt", "a": self.a, "b": self.b}


def fit_platt(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    max_iter: int = 400,
    learning_rate: float = 0.5,
    l2: float = 1e-4,
) -> PlattCalibrator:
    """Fit ``p = sigmoid(a * score + b)`` by deterministic gradient descent."""
    xs = [float(item) for item in scores]
    ys = [1.0 if int(item) else 0.0 for item in labels]
    if not xs or len(xs) != len(ys):
        raise ValueError("scores and labels must be non-empty and the same length")
    positives = sum(ys)
    if positives == 0 or positives == len(ys):
        a = 4.0 if positives else -4.0
        return PlattCalibrator(a=a, b=-a * (sum(xs) / len(xs)))
    a, b = 2.0, -1.0 * (sum(xs) * 2.0 / len(xs))
    n = float(len(xs))
    for _ in range(max(1, int(max_iter))):
        grad_a = l2 * a
        grad_b = 0.0
        for x, y in zip(xs, ys):
            p = _sigmoid(a * x + b)
            error = p - y
            grad_a += error * x
            grad_b += error
        grad_a /= n
        grad_b /= n
        a -= learning_rate * grad_a
        b -= learning_rate * grad_b
        if abs(grad_a) < 1e-7 and abs(grad_b) < 1e-7:
            break
    return PlattCalibrator(a=round(a, 6), b=round(b, 6))


@dataclass
class IsotonicCalibrator:
    xs: list[float] = field(default_factory=list)
    ys: list[float] = field(default_factory=list)

    def predict_proba(self, scores: Iterable[float] | float) -> list[float] | float:
        single = isinstance(scores, (int, float))
        values = [float(scores)] if single else [float(item) for item in scores]
        if not self.xs:
            result = [0.5 for _ in values]
        else:
            result = []
            for value in values:
                if value <= self.xs[0]:
                    result.append(self.ys[0])
                elif value >= self.xs[-1]:
                    result.append(self.ys[-1])
                else:
                    chosen = self.ys[0]
                    for index in range(1, len(self.xs)):
                        if value <= self.xs[index]:
                            left_x, right_x = self.xs[index - 1], self.xs[index]
                            if right_x == left_x:
                                chosen = self.ys[index]
                            else:
                                t = (value - left_x) / (right_x - left_x)
                                chosen = self.ys[index - 1] + t * (self.ys[index] - self.ys[index - 1])
                            break
                    result.append(chosen)
        return result[0] if single else result

    def to_dict(self) -> dict[str, object]:
        return {"kind": "isotonic", "xs": list(self.xs), "ys": list(self.ys)}


def fit_isotonic(scores: Sequence[float], labels: Sequence[int]) -> IsotonicCalibrator:
    """Pool-adjacent-violators isotonic regression (minimum 1 point per label)."""
    xs = [float(item) for item in scores]
    ys = [1.0 if int(item) else 0.0 for item in labels]
    if not xs or len(xs) != len(ys):
        raise ValueError("scores and labels must be non-empty and the same length")
    pairs = sorted(zip(xs, ys), key=lambda pair: pair[0])
    blocks: list[list[float]] = []
    index = 0
    while index < len(pairs):
        x = pairs[index][0]
        total = 0.0
        count = 0.0
        while index < len(pairs) and pairs[index][0] == x:
            total += pairs[index][1]
            count += 1.0
            index += 1
        blocks.append([x, total, count, x])
        while len(blocks) >= 2 and blocks[-2][1] / blocks[-2][2] > blocks[-1][1] / blocks[-1][2]:
            right = blocks.pop()
            left = blocks.pop()
            blocks.append([right[0], left[1] + right[1], left[2] + right[2], left[3]])
    xs_out: list[float] = []
    ys_out: list[float] = []
    for block in blocks:
        mean = block[1] / block[2]
        xs_out.append(round(block[3], 6))
        ys_out.append(round(min(1.0, max(0.0, mean)), 6))
    return IsotonicCalibrator(xs=xs_out, ys=ys_out)


def fit_calibrator(scores, labels, *, method: str = "auto"):
    """Fit isotonic on enough data, otherwise Platt; both are TUNE-only."""
    n = len(list(scores)) if not isinstance(scores, Sequence) else len(scores)
    if str(method).casefold() == "platt":
        return fit_platt(scores, labels)
    if str(method).casefold() == "isotonic":
        return fit_isotonic(scores, labels)
    if n >= 20:
        return fit_isotonic(scores, labels)
    return fit_platt(scores, labels)


@dataclass
class IdentityCalibrator:
    """Documented fallback: identity mapping with scores clamped to [0, 1]."""

    def predict_proba(self, scores: Iterable[float] | float) -> list[float] | float:
        if isinstance(scores, (int, float)):
            return min(1.0, max(0.0, float(scores)))
        return [min(1.0, max(0.0, float(score))) for score in scores]

    def to_dict(self) -> dict[str, object]:
        return {"kind": "identity"}


@dataclass
class CalibrationModel:
    """Serializable calibrator + per-level thresholds chosen on TUNE."""

    calibrator: object
    thresholds: dict[str, float]
    target_precision: dict[str, float]
    details: dict[str, object] = field(default_factory=dict)

    def probability(self, score: float) -> float:
        return float(self.calibrator.predict_proba(float(score)))

    def level(self, score: float, *, calibrated: bool = True) -> str:
        value = self.probability(score) if calibrated else float(score)
        if value + 1e-12 >= self.thresholds.get(
            VERDICT_CONFIRMED, DEFAULT_LEVEL_THRESHOLDS[VERDICT_CONFIRMED]
        ):
            return VERDICT_CONFIRMED
        if value + 1e-12 >= self.thresholds.get(
            VERDICT_POSSIBLE, DEFAULT_LEVEL_THRESHOLDS[VERDICT_POSSIBLE]
        ):
            return VERDICT_POSSIBLE
        return VERDICT_IGNORED

    def to_dict(self) -> dict[str, object]:
        return {
            "calibrator": self.calibrator.to_dict(),
            "thresholds": dict(self.thresholds),
            "target_precision": dict(self.target_precision),
            "details": dict(self.details),
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        return target

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "CalibrationModel":
        calibrator_payload = payload.get("calibrator")
        if not isinstance(calibrator_payload, Mapping):
            raise ValueError("calibration payload has no calibrator mapping")
        kind = str(calibrator_payload.get("kind", "identity")).casefold()
        if kind == "platt":
            calibrator: object = PlattCalibrator(
                a=float(calibrator_payload.get("a", 1.0)),
                b=float(calibrator_payload.get("b", 0.0)),
            )
        elif kind == "isotonic":
            calibrator = IsotonicCalibrator(
                xs=[float(item) for item in calibrator_payload.get("xs", []) or []],
                ys=[float(item) for item in calibrator_payload.get("ys", []) or []],
            )
        elif kind == "identity":
            calibrator = IdentityCalibrator()
        else:
            raise ValueError(f"unknown calibrator kind {kind!r}")
        raw_thresholds = payload.get("thresholds") or payload.get("thresholds_probability") or {}
        thresholds: dict[str, float] = {}
        if isinstance(raw_thresholds, Mapping):
            for level in (VERDICT_CONFIRMED, VERDICT_POSSIBLE):
                value = raw_thresholds.get(level)
                if isinstance(value, Mapping):
                    value = value.get("threshold")
                if value is not None:
                    thresholds[level] = float(value)
        target_precision = payload.get("target_precision")
        return cls(
            calibrator=calibrator,
            thresholds=thresholds,
            target_precision=dict(target_precision) if isinstance(target_precision, Mapping) else {},
            details=dict(payload.get("details") or {}),
        )


def load_calibration_model(path: str | Path) -> tuple[CalibrationModel | None, str]:
    """Load a persisted calibration artifact; return ``(model, source_or_reason)``.

    Accepts either a standalone ``CalibrationModel`` JSON (``save``) or the
    Mission E results JSON (``methods.calibration`` with ``calibrator`` and
    ``thresholds_probability``).  Returns ``(None, reason)`` when the file is
    missing/unreadable so callers can use the documented identity fallback.
    """
    target = Path(path)
    if not target.is_file():
        return None, f"calibration artifact missing: {target}"
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"calibration artifact unreadable: {type(exc).__name__}: {exc}"
    candidate = payload
    if isinstance(payload, Mapping) and "calibrator" not in payload:
        methods = payload.get("methods")
        if isinstance(methods, Mapping):
            entry = methods.get("calibration")
            if isinstance(entry, Mapping) and "calibrator" in entry:
                candidate = {
                    "calibrator": entry.get("calibrator"),
                    "thresholds_probability": entry.get("thresholds_probability") or {},
                    "target_precision": entry.get("target_precision") or {},
                }
    if not isinstance(candidate, Mapping) or "calibrator" not in candidate:
        return None, f"calibration artifact has no calibrator: {target}"
    try:
        return CalibrationModel.from_dict(candidate), str(target)
    except Exception as exc:
        return None, f"calibration artifact invalid: {type(exc).__name__}: {exc}"


def precision_recall_points(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    exposure_hours: float | None = None,
    thresholds: Sequence[float] | None = None,
) -> list[dict[str, float]]:
    """Precision/recall/FP-per-hour curve at unique score thresholds."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    pairs = sorted(zip((float(s) for s in scores), (1 if int(y) else 0 for y in labels)), key=lambda p: -p[0])
    total_pos = sum(y for _s, y in pairs)
    if thresholds is None:
        unique = sorted({s for s, _y in pairs}, reverse=True)
        thresholds = unique + [max(unique) + 1e-6 if unique else 1.0]
    points: list[dict[str, float]] = []
    for threshold in thresholds:
        tp = fp = 0
        for score, label in pairs:
            if score + 1e-12 >= float(threshold):
                if label:
                    tp += 1
                else:
                    fp += 1
        predicted = tp + fp
        precision = tp / predicted if predicted else 0.0
        recall = tp / total_pos if total_pos else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        point = {
            "threshold": round(float(threshold), 6),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "tp": tp,
            "fp": fp,
            "predicted": predicted,
        }
        if exposure_hours is not None and exposure_hours > 0:
            point["fp_per_hour"] = round(fp / float(exposure_hours), 6)
        points.append(point)
    return points


def thresholds_for_target_precision(
    scores: Sequence[float],
    labels: Sequence[int],
    targets: Mapping[str, float] | None = None,
    *,
    exposure_hours: float | None = None,
) -> dict[str, dict[str, float]]:
    """Choose thresholds meeting each target precision with maximum recall."""
    desired = dict(DEFAULT_TARGET_PRECISION)
    if targets:
        desired.update({str(k): float(v) for k, v in targets.items()})
    points = precision_recall_points(scores, labels, exposure_hours=exposure_hours)
    result: dict[str, dict[str, float]] = {}
    for level_name in (VERDICT_CONFIRMED, VERDICT_POSSIBLE):
        target = float(desired.get(level_name, 0.9))
        eligible = [p for p in points if p["tp"] > 0 and p["precision"] + 1e-12 >= target]
        if eligible:
            chosen = min(eligible, key=lambda p: (p["threshold"], -p["recall"]))
        else:
            best_precision = max((p["precision"] for p in points), default=0.0)
            candidates = [p for p in points if p["precision"] == best_precision]
            chosen = max(candidates, key=lambda p: p["threshold"]) if candidates else {
                "threshold": 1.0, "precision": 0.0, "recall": 0.0, "tp": 0, "fp": 0
            }
        result[level_name] = {
            "threshold": round(float(chosen["threshold"]), 6),
            "target_precision": target,
            "achieved_precision": round(float(chosen["precision"]), 6),
            "recall": round(float(chosen["recall"]), 6),
            "tp": int(chosen["tp"]),
            "fp": int(chosen["fp"]),
        }
        if "fp_per_hour" in chosen:
            result[level_name]["fp_per_hour"] = float(chosen["fp_per_hour"])
    confirm = result.get(VERDICT_CONFIRMED, {}).get(
        "threshold", DEFAULT_LEVEL_THRESHOLDS[VERDICT_CONFIRMED]
    )
    possible = result.get(VERDICT_POSSIBLE, {}).get(
        "threshold", DEFAULT_LEVEL_THRESHOLDS[VERDICT_POSSIBLE]
    )
    if possible > confirm:
        result[VERDICT_POSSIBLE]["threshold"] = confirm
    result[VERDICT_IGNORED] = {
        "threshold": result[VERDICT_POSSIBLE]["threshold"],
        "rule": "below possible threshold",
    }
    return result


def _threshold_value(thresholds: Mapping[str, object], level: str, default: float) -> float:
    value = thresholds.get(level, default)
    if isinstance(value, Mapping):
        value = value.get("threshold", default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def classify_scores_levels(
    scores: Sequence[float],
    thresholds: Mapping[str, object],
) -> list[str]:
    confirm = _threshold_value(
        thresholds, VERDICT_CONFIRMED, DEFAULT_LEVEL_THRESHOLDS[VERDICT_CONFIRMED]
    )
    possible = _threshold_value(
        thresholds, VERDICT_POSSIBLE, DEFAULT_LEVEL_THRESHOLDS[VERDICT_POSSIBLE]
    )
    labels: list[str] = []
    for score in scores:
        value = float(score)
        if value + 1e-12 >= confirm:
            labels.append(VERDICT_CONFIRMED)
        elif value + 1e-12 >= possible:
            labels.append(VERDICT_POSSIBLE)
        else:
            labels.append(VERDICT_IGNORED)
    return labels


def calibrate(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    targets: Mapping[str, float] | None = None,
    exposure_hours: float | None = None,
    method: str = "auto",
) -> CalibrationModel:
    """Fit on TUNE scores and derive probabilities/thresholds for levels."""
    calibrator = fit_calibrator(scores, labels, method=method)
    probabilities = list(calibrator.predict_proba(scores))
    threshold_info = thresholds_for_target_precision(
        probabilities, labels, targets, exposure_hours=exposure_hours
    )
    thresholds = {
        VERDICT_CONFIRMED: float(threshold_info[VERDICT_CONFIRMED]["threshold"]),
        VERDICT_POSSIBLE: float(threshold_info[VERDICT_POSSIBLE]["threshold"]),
    }
    details = {
        "threshold_info": threshold_info,
        "pr_curve": precision_recall_points(
            probabilities, labels, exposure_hours=exposure_hours
        ),
        "n": len(probabilities),
        "positives": sum(1 for item in labels if int(item)),
    }
    return CalibrationModel(
        calibrator=calibrator,
        thresholds=thresholds,
        target_precision=dict(targets or DEFAULT_TARGET_PRECISION),
        details=details,
    )


def evaluate_levels(
    scores: Sequence[float],
    labels: Sequence[int],
    thresholds: Mapping[str, object],
    *,
    exposure_hours: float | None = None,
) -> dict[str, object]:
    """Evaluate three-level predictions (test/held-out diagnostics)."""
    predicted = classify_scores_levels(scores, thresholds)
    rows = []
    counts = {VERDICT_CONFIRMED: 0, VERDICT_POSSIBLE: 0, VERDICT_IGNORED: 0}
    for score, label, level in zip(scores, labels, predicted):
        counts[level] = counts.get(level, 0) + 1
        rows.append({"score": float(score), "label": int(label), "level": level})
    confirmed = [
        (float(s), int(y)) for s, y, level in zip(scores, labels, predicted)
        if level == VERDICT_CONFIRMED
    ]
    tp = sum(y for _s, y in confirmed)
    fp = len(confirmed) - tp
    precision = tp / len(confirmed) if confirmed else 0.0
    positives = sum(1 for y in labels if int(y))
    recall = tp / positives if positives else 0.0
    result = {
        "counts": counts,
        "confirmed_tp": tp,
        "confirmed_fp": fp,
        "confirmed_precision": round(precision, 6),
        "confirmed_recall": round(recall, 6),
        "rows": rows,
    }
    if exposure_hours is not None and exposure_hours > 0:
        result["fp_per_hour"] = round(fp / float(exposure_hours), 6)
    return result


__all__ = [
    "CalibrationModel",
    "DEFAULT_CONFIRMED_THRESHOLD",
    "DEFAULT_LEVEL_THRESHOLDS",
    "DEFAULT_POSSIBLE_THRESHOLD",
    "DEFAULT_TARGET_PRECISION",
    "IdentityCalibrator",
    "IsotonicCalibrator",
    "PlattCalibrator",
    "VERDICT_CONFIRMED",
    "VERDICT_IGNORED",
    "VERDICT_POSSIBLE",
    "VERDICTS",
    "calibrate",
    "classify_scores_levels",
    "evaluate_levels",
    "fit_calibrator",
    "fit_isotonic",
    "fit_platt",
    "load_calibration_model",
    "precision_recall_points",
    "thresholds_for_target_precision",
]
