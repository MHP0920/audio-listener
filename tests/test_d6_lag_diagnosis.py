"""D6: running-behind context message and the partial=0 vs partial=4 timing harness."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


class SilentAlerter:
    muted = False

    def stop(self, mute: bool = False) -> None:
        pass

    def unmute(self) -> None:
        pass

    def alert_async(self, *args, **kwargs) -> None:
        pass


def test_running_behind_message_includes_device_model_compute_and_sources(
    qapp, monkeypatch, tmp_path
):
    from audio_whisper import gui

    monkeypatch.setenv("AUDIO_WHISPER_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setattr(gui, "default_evidence_dir", lambda *a, **k: tmp_path / "ev")
    monkeypatch.setattr(gui, "default_quota_path", lambda: tmp_path / "quota.json")
    window = gui.MainWindow(
        alerter=SilentAlerter(),
        transcriber_factory=lambda *a, **k: object(),
    )
    try:
        window.auto_select_checkbox.setChecked(False)
        window.compute_combo.setCurrentIndex(window.compute_combo.findData("cuda"))
        window.compute_type_combo.setCurrentIndex(
            window.compute_type_combo.findData("int8_float16")
        )
        index = window.model_combo.findData("small")
        if index >= 0:
            window.model_combo.setCurrentIndex(index)
        else:
            window.model_combo.setCurrentText("small")
        window.mic_checkbox.setChecked(True)
        window.set_behind(3.25, 2)
        text = window.behind_label.text()
        assert "device=cuda" in text
        assert "model=" in text and "small" in text
        assert "compute=int8_float16" in text or "compute_type=int8_float16" in text
        assert "sources=2" in text
    finally:
        window.close()
        qapp.processEvents()


def test_lag_harness_measures_stages_partial_zero_vs_four(tmp_path):
    script = ROOT / "tools" / "lag_harness.py"
    assert script.is_file(), "tools/lag_harness.py missing"
    out = tmp_path / "lag_table.json"
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--iterations",
            "30",
            "--out",
            str(out),
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    combined = (result.stdout + "\n" + result.stderr).lower()
    assert "offline" in combined or "fake" in combined
    assert out.is_file()
    data = json.loads(out.read_text(encoding="utf-8"))
    limitation = str(data.get("limitation", "")).lower()
    assert "offline" in limitation or "fake" in limitation
    for key in ("partial_0", "partial_4"):
        entry = data[key]
        assert int(entry["iterations"]) >= 30
        for stage in ("transcribe", "match", "runtime_cascade", "evidence"):
            assert stage in entry["stages"], (key, stage)
            stats = entry["stages"][stage]
            assert "median_ms" in stats and "p95_ms" in stats
            assert float(stats["median_ms"]) >= 0.0
            assert float(stats["p95_ms"]) >= 0.0
        assert "matches" in entry and "cascade_calls" in entry
        assert "runtime_detections" in entry
    # The harness measures real work for both settings.
    assert data["partial_0"]["iterations"] == data["partial_4"]["iterations"] == 30
