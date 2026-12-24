"""Single source of truth for Mission E default-on / default-off methods.

Every entry here is mirrored in ``eval/mission_e/results/baseline_vs_new.json``
under ``defaults_decision`` (written by ``eval/mission_e/run_eval.py`` which
reads this module).  A method is enabled only when the HELD-OUT paired
bootstrap 95% confidence interval lower bound of its recall gain over the
Mission D baseline is strictly greater than zero and its FP/hour does not
increase.  The held-out set has only 36 positives (68 clips, 17 per SNR), so
the measured gains are one clip and the paired lower bound is 0.0: every
method therefore stays **OFF** behind a flag, and Mission D defaults are
unchanged.  Runtime code still consumes these flags when a future measured
run sets one to true.
"""
from __future__ import annotations

MISSION_E_DEFAULTS = {
    "multihyp_learned": {
        "enabled_by_default": False,
        "flag": "OFF",
        "reason": (
            "HELD-OUT 3/36 vs baseline 2/36 (gain 1 clip, 0.0833 vs 0.0556); "
            "paired bootstrap 95% CI lower bound of the recall gain is 0.0 "
            "(not > 0), so it stays OFF behind a flag."
        ),
    },
    "calibration": {
        "enabled_by_default": False,
        "flag": "OFF",
        "reason": (
            "HELD-OUT 3/36 vs baseline 2/36 (same 1-clip gain as multihyp); "
            "paired bootstrap 95% CI lower bound of the recall gain is 0.0 "
            "(not > 0), and calibration is not a default threshold replacement."
        ),
    },
    "acoustic_kws": {
        "enabled_by_default": False,
        "flag": "OFF",
        "reason": (
            "HELD-OUT recall 0.0 at baseline FP level and 22.56 FP/hour; "
            "does not beat baseline, so it stays OFF."
        ),
    },
    "alias_boosted": {
        "enabled_by_default": False,
        "flag": "OFF",
        "reason": (
            "HELD-OUT recall 0.0556 vs baseline 0.0556 (no gain), 0 FP/hour; "
            "stays OFF."
        ),
    },
    "cascade": {
        "enabled_by_default": False,
        "flag": "OFF",
        "reason": (
            "Infrastructure for grey-zone escalation; heavy model and "
            "third-party STT are NOT MEASURED (mocked tests only), so it is "
            "not a recall/FP default."
        ),
    },
    "two_streams": {
        "enabled_by_default": False,
        "flag": "OFF",
        "reason": (
            "Source labelling and cross-stream de-duplication are wired into "
            "the runtime unconditionally; this entry is not a recall/FP "
            "detection method."
        ),
    },
}


def enabled(name: str) -> bool:
    """Return whether *name* is enabled by default in :data:`MISSION_E_DEFAULTS`."""
    entry = MISSION_E_DEFAULTS.get(str(name), {})
    return bool(entry.get("enabled_by_default", False))


def flag(name: str) -> str:
    """Return the literal ``"ON"`` / ``"OFF"`` flag for *name*."""
    return "ON" if enabled(name) else "OFF"


__all__ = ["MISSION_E_DEFAULTS", "enabled", "flag"]
