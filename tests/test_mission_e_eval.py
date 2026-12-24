"""Mission E evaluation-set, runner, docs-site and packaging tests."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval" / "mission_e"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import generate_dataset  # noqa: E402
import run_eval  # noqa: E402


def test_default_snr_matrix_and_licences_declared():
    assert tuple(float(level) for level in generate_dataset.SNR_LEVELS) == (10.0, 5.0, 0.0, -5.0)
    readme = (EVAL_DIR / "README.md").read_text(encoding="utf-8")
    for phrase in ("VIVOS", "CC BY-NC-SA 4.0", "MIT", "BSD-3-Clause", "PhoWhisper", "PhoASR"):
        assert phrase in readme, phrase


def test_generator_deterministic_tune_heldout_disjoint_with_negatives(tmp_path):
    root_a = tmp_path / "first" / "mission_e_dataset"
    root_b = tmp_path / "second" / "mission_e_dataset"
    generate_dataset.build_manifests(
        root_a,
        seed=7,
        n_positive=3,
        n_negative=6,
        with_audio=True,
    )
    generate_dataset.build_manifests(
        root_b,
        seed=7,
        n_positive=3,
        n_negative=6,
        with_audio=True,
    )

    def stable_rows(manifest):
        return [
            (
                sample["id"],
                sample["snr_db"],
                sample["reference"],
                tuple(sample["keywords"]),
                tuple(sample.get("negatives") or []),
                sample["condition"],
                sample["negative_type"],
                sample["channel"],
                sample["duration_s"],
                sample["sha256"],
            )
            for sample in manifest["samples"]
        ]

    for split in ("tune", "heldout"):
        manifest_a = run_eval.load_manifest(root_a, split)
        manifest_b = run_eval.load_manifest(root_b, split)
        assert manifest_a["meta"]["counts"]["total_clips"] > 0
        assert manifest_a["meta"]["counts"]["positive_clips"] > 0
        assert manifest_a["meta"]["counts"]["negative_clips"] > 0
        assert set(manifest_a["meta"]["counts"]["by_snr"]) == {"10", "5", "0", "-5"}
        assert manifest_a["meta"]["real_speech"] is True
        assert manifest_a["meta"]["tts_fallback"] is True
        assert stable_rows(manifest_a) == stable_rows(manifest_b)
        samples = manifest_a["samples"]
        assert any(sample["condition"] == "hard_negative" for sample in samples)
        assert any(sample["negative_type"] == "music" for sample in samples)
        assert any(sample["negative_type"] == "silence" for sample in samples)
        assert any(sample.get("channel") == "codec" for sample in samples)
        assert any(sample.get("channel") == "mic" for sample in samples)
        assert any("subscribe" in str(sample["reference"]).lower() for sample in samples)
        assert any("có gì" in str(sample["reference"]).lower() or "con gái" in str(sample["reference"]).lower() for sample in samples)
        for sample in samples[:10]:
            path = root_a / sample["wav"]
            assert path.is_file()
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sample["sha256"]
    tune = run_eval.load_manifest(root_a, "tune")["samples"]
    held = run_eval.load_manifest(root_a, "heldout")["samples"]
    assert not (set(s["id"] for s in tune) & set(s["id"] for s in held))
    assert not (set(s["sha256"] for s in tune) & set(s["sha256"] for s in held))


def test_bootstrap_ci_is_seeded_and_bounded():
    rows = [
        {"id": "a", "snr_db": 10.0, "duration_s": 4.0, "expected": ["x"], "detected": ["x"]},
        {"id": "b", "snr_db": 10.0, "duration_s": 4.0, "expected": ["x"], "detected": []},
        {"id": "c", "snr_db": 0.0, "duration_s": 4.0, "expected": [], "detected": ["x"]},
        {"id": "d", "snr_db": 0.0, "duration_s": 4.0, "expected": [], "detected": []},
    ]
    ci_a = run_eval.bootstrap_metrics(rows, n_boot=100, seed=3)
    ci_b = run_eval.bootstrap_metrics(rows, n_boot=100, seed=3)
    assert ci_a == ci_b
    assert 0.0 <= ci_a["recall_ci95"][0] <= ci_a["recall_ci95"][1] <= 1.0
    assert 0.0 <= ci_a["fp_per_hour_ci95"][0] <= ci_a["fp_per_hour_ci95"][1]
    summary = run_eval.summarize_rows(rows, n_boot=20, seed=1, target_list=["x"])
    assert summary["recall"] == pytest.approx(0.5)
    assert summary["fp"] == 1
    assert set(summary["per_snr"]) == {"10", "0"}
    assert "x" in summary["per_target"]


def test_run_eval_mock_pipeline_writes_required_schema(tmp_path):
    dataset = tmp_path / "mission_e_dataset"
    generate_dataset.build_manifests(
        dataset,
        seed=3,
        n_positive=3,
        n_negative=6,
        with_audio=True,
    )
    results_dir = tmp_path / "results"
    payload = run_eval.run_evaluation(
        dataset,
        results_dir,
        backend=run_eval.MockASRBackend(),
        seed=11,
        bootstrap=25,
        generate_aliases=False,
        measure_acoustic=False,
    )
    assert (results_dir / "baseline_D.json").is_file()
    assert (results_dir / "baseline_vs_new.json").is_file()
    assert (results_dir / "learned_costs.json").is_file()
    assert (results_dir / "alias_generation.json").is_file()
    saved = json.loads((results_dir / "baseline_vs_new.json").read_text(encoding="utf-8"))
    assert {"meta", "splits", "methods", "defaults_decision"} <= set(saved)
    assert {"git_sha", "real_speech", "tts_fallback", "seed", "model", "counts"} <= set(saved["meta"])
    assert {"tune", "heldout"} <= set(saved["splits"])
    assert "baseline_D" in saved["methods"]
    for name in ("multihyp_learned", "alias_boosted", "calibration", "acoustic_kws", "cascade", "two_streams"):
        assert name in saved["methods"]
    baseline_held = saved["methods"]["baseline_D"]["heldout"]
    assert "recall" in baseline_held and "fp_per_hour" in baseline_held and "bootstrap" in baseline_held
    assert "per_snr" in baseline_held and "per_target" in baseline_held
    for name in ("multihyp_learned", "alias_boosted", "calibration"):
        decision = saved["defaults_decision"][name]
        assert "beats_baseline_heldout" in decision and "enabled_by_default" in decision and "flag" in decision
        if not decision["beats_baseline_heldout"]:
            assert decision["flag"] == "OFF" and decision["enabled_by_default"] is False
    assert saved["defaults_decision"]["summary"]["new_default_method"] in {
        "baseline_D", "multihyp_learned", "alias_boosted", "calibration", "acoustic_kws"
    }
    assert saved["baseline_measured_first"] is True
    assert payload["meta"]["measurement"].startswith("MOCK")


def test_docs_site_builds_static_vietnamese_html(tmp_path):
    builder = ROOT / "docs" / "site" / "build.py"
    index = ROOT / "docs" / "site" / "index.html"
    assert builder.is_file() and index.is_file()
    import importlib.util
    spec = importlib.util.spec_from_file_location("mission_e_docs_build", builder)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    target = tmp_path / "site" / "index.html"
    built = module.build(target)
    html = built.read_text(encoding="utf-8")
    for phrase in ("Cài đặt", "Discord webhook", "Khóa API", "Cảnh báo quyền riêng tư", "Xử lý sự cố", "audio_whisper.diagnose"):
        assert phrase in html, phrase
    assert "NOT_LIVE_VERIFIED" in html
    committed = index.read_text(encoding="utf-8")
    for phrase in ("Cài đặt", "Discord webhook", "Khóa API", "Cảnh báo quyền riêng tư", "Xử lý sự cố"):
        assert phrase in committed, phrase
    # Inline Markdown renders (no literal ** markers) with code wrapping CSS.
    assert "**" not in html and "**" not in committed
    assert "<strong>" in html and "<code>" in html
    assert "overflow-wrap:anywhere" in html
    assert "white-space:pre-wrap" in html
    assert "max-width:100%" in html
    # Visible h2 sections with ids, linked from nav with working #anchors.
    assert '<h2 id="chan-doan">' in html and "Chẩn đoán" in html
    assert '<h2 id="xu-ly-su-co">' in html and "Xử lý sự cố" in html
    nav = re.search(r"<nav>(.*?)</nav>", html, re.DOTALL)
    assert nav is not None
    ids = set(re.findall(r'id="([^"]+)"', html))
    anchors = re.findall(r'href="#([^"]+)"', html)
    assert anchors
    for anchor in anchors:
        assert anchor in ids, f"nav href #{anchor} has no matching id"
    for required in ("chan-doan", "xu-ly-su-co"):
        assert required in anchors
        assert f'<a href="#{required}">' in nav.group(1)
    assert '<a href="../REPORT_v6.md">' in html

    # Inline Markdown works in headings, list items and paragraphs.
    snippet = module.markdown_to_html(
        "# **Tiêu đề**\n\n"
        "- **đậm** và `mã`\n\n"
        "## Mục {#muc}\n\n"
        "Xem [liên kết](https://example.org).\n"
    )
    assert "**" not in snippet
    assert "<strong>Tiêu đề</strong>" in snippet
    assert "<strong>đậm</strong>" in snippet
    assert "<code>mã</code>" in snippet
    assert '<a href="https://example.org">liên kết</a>' in snippet
    assert '<h2 id="muc">' in snippet


def test_standalone_packaging_recipe_and_workflow_present():
    build_md = ROOT / "packaging" / "standalone" / "BUILD.md"
    assert build_md.is_file() and build_md.stat().st_size > 500
    text = build_md.read_text(encoding="utf-8")
    for phrase in ("PyInstaller", "Nuitka", "Windows", "Linux", "NOT_LIVE_VERIFIED", "model.bin", "model weights"):
        assert phrase.lower() in text.lower(), phrase
    assert (ROOT / "packaging" / "standalone" / "audio-whisper.spec").is_file()
    assert (ROOT / "packaging" / "standalone" / "build_linux.sh").is_file()
    assert (ROOT / "packaging" / "standalone" / "build_windows.ps1").is_file()
    workflow = (ROOT / ".github" / "workflows" / "standalone.yml").read_text(encoding="utf-8")
    assert "windows-latest" in workflow and "ubuntu-latest" in workflow and "NOT_LIVE_VERIFIED" in workflow
