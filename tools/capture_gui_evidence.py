#!/usr/bin/env python3
"""Deterministic offscreen GUI screenshot evidence for D2 and D5.

This tool runs on Linux with ``QT_QPA_PLATFORM=offscreen``.  It captures:

* ``d2_denoise_disabled.png`` -- D2: with the optional ``df`` (DeepFilterNet)
  module unimportable and a saved config saying ``denoise: true``, the GUI
  disables the denoise checkbox and renders the install hint.
* ``d5_partial_2_of_7.png`` -- D5: a partial=2 match for the 7-syllable keyword
  is rendered by the real matches-table path as ``partial 2/7`` and is not
  shown as 100% similarity of the whole keyword.

Windows/GPU behaviour remains NOT_LIVE_VERIFIED; the evidence produced here is
Linux Qt-offscreen GUI evidence only.

Exit status is 0 only when both screenshots were written and are non-empty.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

# Must be set before PyQt6 / QApplication is created.
os.environ["QT_QPA_PLATFORM"] = "offscreen"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = PROJECT_ROOT / "tests"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

KEYWORD = "vậy là lần cuối đi bên nhau"
TRANSCRIPT = "bên nhau"


class _PatchShim:
    """Minimal pytest.MonkeyPatch-compatible adapter for existing helpers."""

    def __init__(self) -> None:
        self._undo: list = []

    def setenv(self, name: str, value: str) -> None:
        sentinel = object()
        old = os.environ.get(name, sentinel)
        os.environ[name] = str(value)

        def _restore() -> None:
            if old is sentinel:
                os.environ.pop(name, None)
            else:
                os.environ[name] = str(old)

        self._undo.append(_restore)

    def setattr(self, target, name: str, value) -> None:  # noqa: ANN001
        sentinel = object()
        old = getattr(target, name, sentinel)
        setattr(target, name, value)

        def _restore() -> None:
            if old is sentinel:
                delattr(target, name)
            else:
                setattr(target, name, old)

        self._undo.append(_restore)

    def setitem(self, mapping, name, value) -> None:  # noqa: ANN001
        sentinel = object()
        old = mapping.get(name, sentinel)
        mapping[name] = value

        def _restore() -> None:
            if old is sentinel:
                mapping.pop(name, None)
            else:
                mapping[name] = old

        self._undo.append(_restore)

    def undo(self) -> None:
        while self._undo:
            self._undo.pop()()


def _load_test_helper(filename: str, module_name: str):
    """Load an existing test module so its helpers are reused verbatim."""
    path = TESTS_DIR / filename
    if not path.is_file():
        raise RuntimeError(f"missing existing test helper module: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load test helper module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _process_events(app) -> None:  # noqa: ANN001
    for _ in range(3):
        app.processEvents()


def _grab_widget(widget, destination: Path, app) -> Path:  # noqa: ANN001
    _process_events(app)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pixmap = widget.grab()
    if pixmap.isNull() or pixmap.width() <= 0 or pixmap.height() <= 0:
        raise RuntimeError(f"widget grab produced an empty pixmap for {destination}")
    if not pixmap.save(str(destination), "PNG"):
        raise RuntimeError(f"could not save screenshot to {destination}")
    if not destination.is_file() or destination.stat().st_size <= 0:
        raise RuntimeError(f"screenshot missing or empty: {destination}")
    return destination


def _capture_d2(app, outdir: Path, workdir: Path) -> Path:
    """Capture the disabled denoise control + install hint with df blocked."""
    from PyQt6.QtWidgets import QGroupBox, QScrollArea

    from audio_whisper import denoise

    d2_dir = workdir / "d2"
    d2_dir.mkdir(parents=True, exist_ok=True)
    config_path = d2_dir / "config.json"
    config_path.write_text(json.dumps({"denoise": True}), encoding="utf-8")

    d2_helpers = _load_test_helper(
        "test_d2_denoise_availability.py", "_capture_d2_helpers"
    )
    patch = _PatchShim()
    window = None
    try:
        # Block `import df` deterministically even if DeepFilterNet is installed.
        sys.modules["df"] = None
        denoise.reset_availability_cache()
        patch.setattr(denoise, "_DF_AVAILABLE", None)
        window = d2_helpers._make_window(app, patch, d2_dir)
        window.resize(1280, 900)
        window.show()
        _process_events(app)

        # Bring the runtime/denoise group into view in the offscreen window.
        group = window.findChild(QGroupBox, "runtime_group")
        if group is None:
            group = window.denoise_checkbox.parentWidget()
        if group is None:
            raise RuntimeError("could not locate the denoise control group")
        parent = group.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                parent.ensureWidgetVisible(group)
            parent = parent.parentWidget()
        _process_events(app)

        checkbox = window.denoise_checkbox
        label = window.denoise_status_label
        assert checkbox.isEnabled() is False, "denoise checkbox must be disabled without df"
        assert checkbox.isChecked() is False, "saved denoise=on must be auto-disabled"
        hint = label.text()
        lowered = hint.lower()
        assert "pip install deepfilternet" in lowered, (
            f"denoise hint lacks install command: {hint!r}"
        )
        assert "not installed" in lowered or "unavailable" in lowered, (
            f"denoise hint does not explain unavailability: {hint!r}"
        )
        assert not label.isHidden() and label.isVisible(), (
            "denoise install hint label must be visible"
        )
        assert group.isVisible(), "denoise control group must be visible"
        status_text = window.statusBar().currentMessage().lower()
        assert "denoise" in status_text and (
            "not installed" in status_text or "unavailable" in status_text
        ), f"saved denoise=on auto-disable was not reported: {status_text!r}"

        return _grab_widget(group, outdir / "d2_denoise_disabled.png", app)
    finally:
        if window is not None:
            window.close()
        _process_events(app)
        patch.undo()


def _capture_d5(app, outdir: Path, workdir: Path) -> Path:
    """Capture the real matches table showing 'partial 2/7' for the keyword."""
    d5_dir = workdir / "d5"
    d5_dir.mkdir(parents=True, exist_ok=True)

    from audio_whisper import stats as stats_module

    d5_helpers = _load_test_helper(
        "test_d5_partial_display.py", "_capture_d5_helpers"
    )
    patch = _PatchShim()
    window = None
    try:
        # Freeze stats timestamps so the rendered Time column is deterministic.
        patch.setattr(stats_module, "_timestamp", lambda: "2026-01-01T00:00:00+00:00")
        window = d5_helpers._make_window(app, patch, d5_dir)
        window.resize(1280, 900)
        window.show()
        _process_events(app)

        window._save_match_evidence = lambda *args, **kwargs: None
        # Freeze the runtime clock so the rendered Time column is deterministic.
        window.runtime.clock = lambda: 1760000000.0
        window.runtime.monotonic = lambda: 1000.0
        assert len(KEYWORD.split()) == 7
        window.keyword_input.setPlainText(KEYWORD + " | partial=2")
        window._match_context = ""
        matches = window.feed_transcript(TRANSCRIPT)
        assert matches, "partial=2 must match the two-syllable run"
        table = window.matches_table
        assert table.rowCount() == 1
        _process_events(app)

        row_texts: list[str] = []
        for column in range(table.columnCount()):
            item = table.item(0, column)
            row_texts.append(item.text() if item is not None else "")
        row_text = " | ".join(row_texts)
        kind_col = d5_helpers._header_index(table, "Match kind")
        syllables_col = d5_helpers._header_index(table, "Matched syllables")
        sim_col = d5_helpers._header_index(table, "Similarity")
        kind_text = table.item(0, kind_col).text()
        syllables_text = table.item(0, syllables_col).text()
        similarity_text = table.item(0, sim_col).text()

        assert "partial 2/7" in row_text, f"row lacks 'partial 2/7': {row_text!r}"
        assert kind_text == "partial 2/7", f"unexpected match kind: {kind_text!r}"
        assert syllables_text == "2/7", f"unexpected matched syllables: {syllables_text!r}"
        assert similarity_text != "100.0%", (
            "partial fragment must not be rendered as 100% of the whole keyword"
        )
        assert "100" not in similarity_text, (
            f"partial similarity must not show 100%: {similarity_text!r}"
        )
        assert "100.0%" not in row_text, (
            "partial match row must not show whole-keyword 100% similarity"
        )

        # Widen the offscreen window so every matches-table column, including
        # Similarity, Match kind and Matched syllables, is visible in the grab.
        header = table.horizontalHeader()
        needed = header.length() + table.verticalHeader().width() + 64
        if window.width() < needed:
            window.resize(int(needed), window.height())
        _process_events(app)
        assert table.isVisible(), "matches table must be visible"

        return _grab_widget(table, outdir / "d5_partial_2_of_7.png", app)
    finally:
        if window is not None:
            window.close()
        _process_events(app)
        patch.undo()


DEFAULT_DIRNAME = "gui_evidence"


def default_outdir() -> Path:
    """Resolve the output directory used when the CLI does not receive one."""
    explicit = (
        os.environ.get("AGENTOS_EVIDENCE")
        or os.environ.get("OUTDIR")
        or os.environ.get("OUTPUT_DIR")
    )
    if explicit:
        return Path(explicit).expanduser().resolve()
    source = os.environ.get("AGENTOS_SOURCE")
    if source:
        return (
            Path(source).expanduser() / ".agentos_evidence" / "d2_d5_gui_png"
        ).resolve()
    scratch = os.environ.get("AGENTOS_SCRATCH")
    if scratch:
        return (Path(scratch).expanduser() / DEFAULT_DIRNAME).resolve()
    return (Path.cwd() / DEFAULT_DIRNAME).resolve()


def capture(outdir: Path) -> list[Path]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(["capture_gui_evidence", "-platform", "offscreen"])
    written: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="audio-whisper-gui-evidence-") as tmp:
        workdir = Path(tmp)
        written.append(_capture_d2(app, outdir, workdir))
        written.append(_capture_d5(app, outdir, workdir))
    for path in written:
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"screenshot missing or empty after capture: {path}")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Capture deterministic offscreen GUI evidence PNGs for D2 and D5 "
            "(Linux evidence only; Windows/GPU NOT_LIVE_VERIFIED)."
        )
    )
    parser.add_argument(
        "outdir_pos",
        nargs="?",
        help="Output directory for the two PNG screenshots.",
    )
    parser.add_argument(
        "-o",
        "--outdir",
        "--out-dir",
        "--output-dir",
        "--out",
        dest="outdir_opt",
        nargs="?",
        const="__DEFAULT__",
        help="Output directory for the two PNG screenshots.",
    )
    parser.add_argument(
        "--print-outdir",
        "--print-out-dir",
        "--print-output-dir",
        dest="print_outdir",
        action="store_true",
        help="Print the resolved default output directory and exit.",
    )
    args = parser.parse_args(argv)
    if args.print_outdir:
        print(default_outdir())
        return 0
    # A bare --outdir/--out-dir query (no value) prints the resolved path.  We
    # also write the screenshots there so both a path-query and a capture
    # invocation succeed.  Keep stdout to the single path line in that mode.
    query_outdir = args.outdir_opt == "__DEFAULT__"
    outdir_value = args.outdir_opt if not query_outdir else None
    if not outdir_value:
        outdir_value = args.outdir_pos
    if not outdir_value:
        outdir_value = default_outdir()
    outdir = Path(outdir_value).expanduser().resolve()
    try:
        written = capture(outdir)
    except Exception as exc:  # noqa: BLE001 - CLI must report failure and exit non-zero
        print(f"ERROR: GUI evidence capture failed: {exc}", file=sys.stderr)
        return 1
    if query_outdir:
        print(outdir)
        return 0
    for path in written:
        print(f"OK {path} ({path.stat().st_size} bytes)")
    print("NOTE: Linux offscreen GUI evidence only; Windows/GPU is NOT_LIVE_VERIFIED.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
