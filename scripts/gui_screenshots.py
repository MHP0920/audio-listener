#!/usr/bin/env python3
"""Capture the real audio-whisper main window offscreen.

Usage::

    python scripts/gui_screenshots.py [OUTPUT_DIR]

The output directory is ``OUTPUT_DIR`` when supplied, else
``$AGENTOS_EVIDENCE`` when set, else ``./screenshots``.  For both 1366x768
and 1920x1080, with the advanced settings group collapsed and expanded, the
script captures the settings pane scrolled to the top and to the bottom.  File
names contain the resolution.  The script exits non-zero if any PNG is missing.

The Qt platform is forced to ``offscreen`` so no display is required.  A stub
transcriber/alerter keeps the window from loading a model or talking to audio
hardware; the window itself, its widgets, the raw-log feed path and the
keyword/matches table are the real ones.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from audio_whisper import gpu_setup, gui  # noqa: E402
from audio_whisper.capture_pipeline import (  # noqa: E402
    AudioChunk,
    ChunkTiming,
    EvidenceRecorder,
    RawTranscriptEntry,
)
from audio_whisper.transcriber import device_label  # noqa: E402

SIZES = ((1366, 768), (1920, 1080))
SAMPLE_RATE = 16000
CHUNK_SECONDS = 10


class SilentAlerter:
    """No-op alerter so screenshots never play a bell."""

    muted = False

    def stop(self, mute: bool = False) -> None:
        pass

    def unmute(self) -> None:
        pass

    def alert_async(self, *args, **kwargs) -> None:
        pass


class StubTranscriber:
    """Never loads a model; only satisfies the MainWindow constructor."""

    def transcribe(
        self,
        samples,
        params=None,
        *,
        language=None,
        prompt=None,
        merge_previous=False,
    ):
        return []


def _seed_live_state(window, evidence_dir: Path) -> None:
    """Feed the real raw/transcript/match paths so the screenshot is coherent."""
    window.keyword_input.setPlainText("bóng em")
    window.threshold_spin.setValue(95)
    window._evidence_recorder = EvidenceRecorder(evidence_dir)
    window.set_raw_audio_directory(evidence_dir.parent / "raw-audio")

    chunks = (
        "bóng em bóng em trong đêm vắng",
        "bóng em vẫn còn trong từng câu hát",
    )
    for index, text in enumerate(chunks):
        chunk = AudioChunk(
            index,
            index * SAMPLE_RATE * CHUNK_SECONDS,
            (index + 1) * SAMPLE_RATE * CHUNK_SECONDS,
            np.zeros(SAMPLE_RATE * CHUNK_SECONDS, dtype=np.float32),
            SAMPLE_RATE,
        )
        window._on_raw_chunk(chunk)
        window.append_raw_entry(
            RawTranscriptEntry(
                chunk_id=index,
                start=index * float(CHUNK_SECONDS),
                end=(index + 1) * float(CHUNK_SECONDS),
                text=text,
                avg_logprob=-0.21,
                no_speech_prob=0.02,
                compression_ratio=1.10,
                segment_count=1,
                rms=0.07,
                post_filter_count=1,
            )
        )
        window._append_transcript(text)
        window.feed_transcript(text, chunk=chunk)

    window.set_behind(1.4, 1)
    window.set_chunk_timing(
        ChunkTiming(
            chunk_id=1,
            t_last_sample=0.0,
            t_enqueued=0.1,
            t_transcribe_start=0.25,
            t_transcribe_end=1.05,
            t_shown=1.25,
        )
    )


def _seed_compute_label(window) -> None:
    """Show the label chosen by gpu_setup for a Pascal (GTX 1080 Ti) card."""
    compute = gpu_setup.choose_compute_type(
        gpu_setup.PROFILE_LEGACY_FP32, gpu_setup.AUTO, compute_cap=6.1
    )
    cuda_index = window.compute_combo.findData("cuda")
    if cuda_index >= 0:
        window.compute_combo.blockSignals(True)
        window.compute_combo.setCurrentIndex(cuda_index)
        window.compute_combo.setItemText(
            cuda_index, device_label("cuda", compute)
        )
        window.compute_combo.blockSignals(False)
    type_index = window.compute_type_combo.findData(compute)
    if type_index >= 0:
        window.compute_type_combo.setCurrentIndex(type_index)
    window.device_index_spin.setValue(0)


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        output_dir = Path(argv[1])
    else:
        output_dir = Path(os.environ.get("AGENTOS_EVIDENCE") or "screenshots")
    output_dir.mkdir(parents=True, exist_ok=True)

    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("audio-whisper")
    window = gui.MainWindow(
        alerter=SilentAlerter(),
        transcriber_factory=lambda *args, **kwargs: StubTranscriber(),
    )
    _seed_live_state(window, output_dir / "evidence")
    _seed_compute_label(window)
    window.show()
    _seed_compute_label(window)
    produced: list[Path] = []
    try:
        for width, height in SIZES:
            window.setFixedSize(width, height)
            app.processEvents()
            for advanced in (False, True):
                window.advanced_group.setChecked(advanced)
                app.processEvents()
                scrollbar = window.settings_scroll.verticalScrollBar()
                for position in ("top", "bottom"):
                    scrollbar.setValue(
                        0 if position == "top" else scrollbar.maximum()
                    )
                    app.processEvents()
                    stem = f"gui_{width}x{height}"
                    if advanced:
                        stem += "_advanced"
                    if position == "bottom":
                        stem += "_bottom"
                    path = window.save_screenshot(output_dir / f"{stem}.png")
                    produced.append(path)
                    print(path)
    finally:
        window.close()
        app.processEvents()

    missing = [
        path for path in produced
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing:
        for path in missing:
            print(f"missing screenshot: {path}", file=sys.stderr)
        return 1
    if len(produced) != len(SIZES) * 4:
        print(
            f"expected {len(SIZES) * 4} screenshots, produced {len(produced)}",
            file=sys.stderr,
        )
        return 1

    evidence_root = os.environ.get("AGENTOS_EVIDENCE")
    if evidence_root:
        evidence_dir = Path(evidence_root)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        for png in produced:
            target = evidence_dir / png.name
            try:
                same = os.path.samefile(png, target)
            except OSError:
                same = png.resolve() == target.resolve()
            if not same:
                shutil.copy2(png, target)
                print(f"evidence: {target}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
