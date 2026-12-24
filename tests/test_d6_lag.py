"""Controller entrypoint for the D6 lag diagnosis tests.

Kept as a thin alias so ``pytest tests/test_d6_lag.py`` exercises the same
diagnosis and timing-harness tests as ``tests/test_d6_lag_diagnosis.py``.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).with_name("test_d6_lag_diagnosis.py")
_SPEC = importlib.util.spec_from_file_location("_d6_lag_diagnosis_impl", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

qapp = _MODULE.qapp
test_running_behind_message_includes_device_model_compute_and_sources = (
    _MODULE.test_running_behind_message_includes_device_model_compute_and_sources
)
test_lag_harness_measures_stages_partial_zero_vs_four = (
    _MODULE.test_lag_harness_measures_stages_partial_zero_vs_four
)
