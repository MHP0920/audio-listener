"""Mission F traceability/evidence checks (JOB 0 and bottleneck evidence).

These tests run against the real committed artifacts and real harness/split
modules, not mocks.  They fail if the JOB 0 record loses commands/outputs/
verdicts, if the final plan stops reflecting measured F6/F7 facts, or if the
bottleneck report citations, directions/trade-offs or measured table stop
agreeing with the repo and `results/baseline_and_final.json`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MISSION_F_DIR = ROOT / "eval" / "mission_f"
if str(MISSION_F_DIR) not in sys.path:
    sys.path.insert(0, str(MISSION_F_DIR))

import split as mf_split  # noqa: E402


def _load_run_eval():
    path = MISSION_F_DIR / "run_eval.py"
    spec = importlib.util.spec_from_file_location("mission_f_run_eval_trace_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


re_mod = _load_run_eval()


def _load_check_facts_job0():
    path = MISSION_F_DIR / "check_facts_job0.py"
    spec = importlib.util.spec_from_file_location("mission_f_check_facts_job0_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


cf_mod = _load_check_facts_job0()


def _facts() -> dict:
    return json.loads((MISSION_F_DIR / "results" / "facts_job0.json").read_text(encoding="utf-8"))


def _results() -> dict:
    return json.loads(
        (MISSION_F_DIR / "results" / "baseline_and_final.json").read_text(encoding="utf-8")
    )


def _markdown(name: str) -> str:
    return (MISSION_F_DIR / name).read_text(encoding="utf-8")


def _report_section(report: str, heading: str) -> str:
    pattern = re.compile(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", re.M | re.S)
    match = pattern.search(report)
    assert match, f"missing REPORT.md section: {heading}"
    return match.group(1)


def _manifest_sha256() -> str:
    return hashlib.sha256((MISSION_F_DIR / "split_manifest.json").read_bytes()).hexdigest()


def test_facts_job0_all_items_have_real_commands_outputs_and_verdicts():
    facts = _facts()
    assert facts["mission"] == "mission_f"
    assert facts["base_lkg"] == re_mod.BASE_LKG_SHA
    entries = facts["facts"]
    assert [item["id"] for item in entries] == [f"F{i}" for i in range(1, 9)]
    md = _markdown("facts_job0.md")
    report = _markdown("REPORT.md")
    for item in entries:
        fid = item["id"]
        for key in ("question", "command", "output", "verdict", "status", "evidence_path"):
            value = item.get(key)
            assert isinstance(value, str) and value.strip(), (fid, key)
        assert item["verdict"] == "held", fid
        assert len(item["command"].strip()) >= 15, fid
        assert len(item["output"].strip()) >= 40, fid
        section = re.search(rf"^## {fid} — .*?(?=^## |\Z)", md, re.M | re.S)
        assert section, f"missing facts_job0.md section for {fid}"
        body = section.group(0)
        assert "Command" in body and ("Output" in body or "Evidence" in body), fid
        assert "Verdict: **held" in body, fid

    by_id = {item["id"]: item for item in entries}
    required_tokens = {
        "F5": ("0.1875", "0.3125", "0.4375"),
        "F6": ("tp=23", "tp=31", "tp=62", "64", "70", "170"),
        "F7": ("0.095238", "0.09375", "4.0", "DeepFilterNet"),
        "F8": ("246", "381", "1143"),
    }
    for fid, tokens in required_tokens.items():
        output = by_id[fid]["output"]
        for token in tokens:
            assert token in output, (fid, "json output", token)
            assert token in md, (fid, "facts_job0.md", token)
    for token in ("6/32", "10/32", "14/32"):
        assert token in by_id["F5"]["output"]
    for token in ("0.1875", "0.3125", "0.4375", "6/32", "10/32", "14/32"):
        assert token in report
    for token in ("tp=23", "tp=31", "tp=62", "64", "70", "170"):
        assert token in report
    for token in ("0.095238", "0.09375", "4.0", "DeepFilterNet"):
        assert token in report
    for token in ("246", "381"):
        assert token in report


def test_facts_job0_plan_changes_match_final_config_and_results():
    md = _markdown("facts_job0.md")
    report = _markdown("REPORT.md")
    results = _results()
    plan_match = re.search(r"^## PLAN CHANGES\n(.*?)\Z", md, re.M | re.S)
    assert plan_match, "facts_job0.md must contain a PLAN CHANGES section"
    plan = " ".join(plan_match.group(1).split())
    assert "F6 rejects keyword-bias" in plan
    assert "F7 keeps denoise OFF" in plan
    assert "0.80" in plan and "threshold" in plan.lower()
    assert "meets_rule=true" in plan

    dev_final = results["final"]["dev"]
    held_final = results["final"]["heldout"]
    dev_expected = (
        f"dev final small: TP {dev_final['tp']}/360 FP {dev_final['fp']} "
        f"precision {dev_final['precision']:.1f} recall {dev_final['recall']:.6f} "
        f"F1 {dev_final['f1']:.6f} FP/h {dev_final['fp_per_hour']:.1f}"
    )
    held_recall = f"{held_final['recall']:.6f}".rstrip("0")
    held_expected = (
        f"held-out final small: TP {held_final['tp']}/360 FP {held_final['fp']} "
        f"precision {held_final['precision']:.1f} recall {held_recall} "
        f"F1 {held_final['f1']:.6f} FP/h {held_final['fp_per_hour']:.1f}"
    )
    assert dev_final["tp"] == 44 and dev_final["fp"] == 0
    assert held_final["tp"] == 27 and held_final["fp"] == 0
    assert dev_expected in plan, dev_expected
    assert held_expected in plan, held_expected

    for split in ("dev", "heldout"):
        block = results["final"][split]
        base = results["baseline"][split]
        comp = results["comparison"][split]
        assert comp["meets_rule"] is True, split
        assert comp["fp_per_hour_not_worse"] is True, split
        assert block["fp_per_hour"] <= base["fp_per_hour"], split
        assert block["f1"] > base["f1"], split
        assert f"+{comp['f1_gain']:.6f}" in plan, (split, "f1_gain")
        ci = comp["paired_f1"]["gain_ci95"]
        assert f"[{ci[0]:.6f}, {ci[1]:.6f}]" in plan, (split, "f1_ci")
        assert f"{comp['paired_f1']['se']:.6f}" in plan, (split, "f1_se")
        rc = comp["paired_recall"]["gain_ci95"]
        assert f"{comp['recall_gain']:+.6f}" in plan or f"{comp['paired_recall']['gain_mean']:+.6f}" in plan
        assert f"[{rc[0]:.6f}, {rc[1]:.6f}]" in plan, (split, "recall_ci")
    assert "final small (hotwords off)" in report
    assert "denoise stays off" in report.lower()
    assert "Threshold fixed from dev noise before held-out" in report
    assert "Absolute held-out recall remains low" in report
    assert "ceiling" in report and "relative" in report


def test_bottleneck_evidence_citations_directions_and_table_match_repo():
    report = _markdown("REPORT.md")
    results = _results()
    section1 = _report_section(report, "1. Evidence-cited bottleneck analysis")
    section2 = _report_section(report, "2. Directions and trade-offs")
    assert "ASR recall bottleneck" in section1
    assert "cannot match text the ASR never emits" in section1
    assert "Acoustic KWS" in section1
    assert "underpowered" in section1

    citation_re = re.compile(
        r"((?:docs|eval|audio_whisper|tests|records|scripts)/[A-Za-z0-9_./-]+\.(?:py|md))"
        r":((?:[0-9]+(?:-[0-9]+)?)(?:,[0-9]+(?:-[0-9]+)?)*)"
    )
    cites = sorted(set(citation_re.findall(report)))
    assert len(cites) >= 8
    for file_rel, spec in cites:
        path = ROOT / file_rel
        assert path.is_file(), file_rel
        lines = path.read_text(encoding="utf-8").splitlines()
        for part in spec.split(","):
            start_text, _, end_text = part.partition("-")
            start = int(start_text)
            end = int(end_text) if end_text else start
            assert 1 <= start <= end <= len(lines), (file_rel, spec, len(lines))

    rep_lines = (ROOT / "docs" / "REPORT_v6.md").read_text(encoding="utf-8").splitlines()
    cited_82_91 = "\n".join(rep_lines[81:91])
    assert "0.055556" in cited_82_91 and "0.083333" in cited_82_91
    assert "cô gái" in cited_82_91 and "0.222222" in cited_82_91
    cited_92_98 = "\n".join(rep_lines[91:98])
    assert "[0.0, 0.0909]" in cited_92_98
    cited_110_114 = "\n".join(rep_lines[109:114])
    assert "0.000000" in cited_110_114 and "22.561367" in cited_110_114
    trans_lines = (ROOT / "audio_whisper" / "transcriber.py").read_text(encoding="utf-8").splitlines()
    assert "large-v3-turbo-ct2" in trans_lines[14]
    me_lines = (ROOT / "eval" / "mission_e" / "run_eval.py").read_text(encoding="utf-8").splitlines()
    me_cited = "\n".join(me_lines[65:109])
    assert "faster-whisper-tiny" in me_cited and "CPU faster-whisper backend" in me_cited
    den_lines = (ROOT / "audio_whisper" / "denoise.py").read_text(encoding="utf-8").splitlines()
    assert "DENOISE_DEFAULT = False" in den_lines[6]
    den_functions = "\n".join(den_lines[31:43])
    assert "def load_denoiser" in den_functions and "def apply_denoise" in den_functions

    bullets = [line for line in section2.splitlines() if line.startswith("- **")]
    assert len(bullets) == 3, bullets
    assert "CHOSEN" in bullets[0] and "stronger ASR" in bullets[0]
    assert "rejected" in bullets[1].lower() and "denoise" in bullets[1].lower()
    assert "rejected" in bullets[2].lower() and (
        "matcher" in bullets[2].lower() or "acoustic-KWS" in bullets[2].lower()
    )
    assert "RTF" in section2 and "RSS" in section2
    assert "4 FP/h" in section2 or "4.0" in section2
    assert "22.6 FP/h" in section2 or "22.6" in section2

    rows = [
        line
        for line in report.splitlines()
        if line.startswith("|")
        and ("LKG tiny baseline" in line or "final small" in line)
    ]
    assert len(rows) == 4, rows
    expectations = (
        ("dev", "baseline", "LKG tiny baseline"),
        ("dev", "final", "final small"),
        ("held-out", "baseline", "LKG tiny baseline"),
        ("held-out", "final", "final small"),
    )
    for split_label, version, label in expectations:
        split_key = "heldout" if split_label == "held-out" else split_label
        block = results[version][split_key]
        matching = [
            row
            for row in rows
            if row.startswith(f"| {split_label} |") and label in row
        ]
        assert len(matching) == 1, (split_label, version, matching)
        row = matching[0]
        assert f"{block['tp']}/{block['expected_total']}" in row
        assert f"| {block['fp']} |" in row
        assert f"{block['precision']:.3f}" in row
        assert f"{block['recall']:.6f}" in row
        assert f"{block['f1']:.6f}" in row
        assert f"{block['keyword_free_hours']:.1f} h" in row
        recall_ci = block["bootstrap"]["recall_ci95"]
        f1_ci = block["bootstrap"]["f1_ci95"]
        assert f"[{recall_ci[0]:.6f}, {recall_ci[1]:.6f}]" in row
        assert f"[{f1_ci[0]:.6f}, {f1_ci[1]:.6f}]" in row
        assert f"{block['fp_per_hour']:.1f} [" in row

    for split in ("dev", "heldout"):
        comp = results["comparison"][split]
        assert comp["meets_rule"] is True
        assert f"+{comp['f1_gain']:.6f}" in report
        ci = comp["paired_f1"]["gain_ci95"]
        assert f"[{ci[0]:.6f}, {ci[1]:.6f}]" in report
        assert f"{comp['paired_f1']['se']:.6f}" in report


def test_committed_results_have_counts_ci_variance_and_heldout_gate():
    results = _results()
    assert results["meta"]["mission"] == "mission_f"
    assert results["meta"]["base_lkg"] == re_mod.BASE_LKG_SHA
    assert results["meta"]["seed"] == re_mod.DEFAULT_SEED == 20261219
    assert results["meta"]["lkg_matcher_sha256"] == re_mod.LKG_MATCHER_SHA256
    assert results["meta"]["lkg_matcher_source_sha256"] == re_mod.LKG_MATCHER_SOURCE_SHA256
    noise = results["meta"]["noise_conditions"]
    assert noise["snrs_db"] == [10.0, 5.0, 0.0, -5.0]
    assert noise["noises"] == ["babble", "keyboard", "room"]
    assert noise["overlap"] is True and noise["sir_db"] == 3.0
    assert "libopus" in noise["codec"] and "16 kbit/s" in noise["codec"]
    assert "packet loss" in noise["codec"]
    leak = results["leakage_check"]
    assert leak["passed"] is True
    assert leak["records_checked"] == 900
    assert leak["manifest_sha256"] == _manifest_sha256()

    for version in ("baseline", "final"):
        for split in ("dev", "heldout"):
            block = results[version][split]
            for key in (
                "clips", "expected_total", "tp", "fp", "fn", "precision",
                "recall", "f1", "fp_keyword_free", "keyword_free_hours",
                "fp_per_hour", "fp_all_per_hour", "per_class", "counts",
                "bootstrap", "repeated_run_variance", "run_metrics", "runs",
                "outcomes_compact", "leakage_check", "manifest_sha256",
                "transcribe",
            ):
                assert key in block, (version, split, key)
            assert block["clips"] == 450
            assert block["expected_total"] == 360
            assert block["keyword_free_hours"] == pytest.approx(0.5, abs=1e-6)
            assert block["runs"] == 3
            assert len(block["run_metrics"]) == 3
            assert block["leakage_check"]["passed"] is True
            counts = block["counts"]
            assert counts["expected"] == block["expected_total"]
            assert counts["tp"] == block["tp"]
            assert counts["fp"] == block["fp"]
            assert counts["fn"] == block["fn"] == block["expected_total"] - block["tp"]
            assert set(block["per_class"]) == set(re_mod.TARGETS)
            for target, cls in block["per_class"].items():
                assert cls["expected"] == 120, (version, split, target)
                assert cls["tp"] + cls["fn"] == cls["expected"]
                assert counts["by_class"][target]["tp"] == cls["tp"]
                assert counts["by_class"][target]["fp"] == cls["fp"]
            assert sum(c["expected"] for c in block["per_class"].values()) == block["expected_total"]
            assert sum(c["tp"] for c in block["per_class"].values()) == block["tp"]
            assert sum(c["fp"] for c in block["per_class"].values()) == block["fp"]

            boot = block["bootstrap"]
            for ci_key in (
                "precision_ci95", "recall_ci95", "f1_ci95",
                "keyword_free_fp_per_hour_ci95",
            ):
                bounds = boot.get(ci_key)
                assert isinstance(bounds, list) and len(bounds) == 2, (version, split, ci_key)
                assert bounds[0] <= bounds[1], (version, split, ci_key, bounds)

            variance = block["repeated_run_variance"]
            for key in ("precision", "recall", "f1", "fp_per_hour"):
                assert key in variance, (version, split, key)
                assert variance[key] == pytest.approx(0.0, abs=1e-12)
            for run in block["run_metrics"]:
                assert run["tp"] == block["tp"] and run["fp"] == block["fp"]
                assert run["precision"] == block["precision"]
                assert run["recall"] == block["recall"]
                assert run["f1"] == block["f1"]
                assert run["fp_per_hour"] == block["fp_per_hour"]

            compact = block["outcomes_compact"]
            assert compact["clips"] == 450
            assert len(compact["encoding"]) == 450
            rows = re_mod.decode_outcomes(block)
            expected = sum(len(row["expected"]) for row in rows)
            detected = sum(len(row["detected"]) for row in rows)
            tp = sum(len(set(row["expected"]) & set(row["detected"])) for row in rows)
            assert expected == block["expected_total"]
            assert tp == block["tp"]
            assert detected - tp == block["fp"]

    assert results["baseline"]["dev"]["tp"] == 19 and results["baseline"]["dev"]["fp"] == 0
    assert results["baseline"]["heldout"]["tp"] == 12 and results["baseline"]["heldout"]["fp"] == 0
    assert results["final"]["dev"]["tp"] == 44 and results["final"]["dev"]["fp"] == 0
    assert results["final"]["heldout"]["tp"] == 27 and results["final"]["heldout"]["fp"] == 0
    assert results["final"]["heldout"]["precision"] == 1.0
    assert results["final"]["heldout"]["recall"] == pytest.approx(0.075, abs=1e-6)
    assert results["final"]["heldout"]["f1"] == pytest.approx(0.139535, abs=1e-6)

    for split in ("dev", "heldout"):
        comp = results["comparison"][split]
        assert comp["meets_rule"] is True
        assert comp["fp_per_hour_not_worse"] is True
        assert comp["paired_f1"]["clips_paired"] == 450
        assert comp["paired_recall"]["clips_paired"] == 450
        assert comp["paired_f1"]["se"] > 0.0
        assert comp["paired_f1"]["lower_bound"] == comp["paired_f1"]["gain_ci95"][0] > 0.0
        assert comp["required_margin"] == pytest.approx(
            max(0.05, 2.0 * comp["paired_f1"]["se"]), abs=1e-5
        )
        assert comp["f1_gain"] >= comp["required_margin"] - 1e-12
        assert results["final"][split]["f1"] > results["baseline"][split]["f1"]
        assert results["final"][split]["fp_per_hour"] <= results["baseline"][split]["fp_per_hour"]


def test_committed_split_manifest_matches_regeneration_and_default_eval_seed():
    manifest = json.loads((MISSION_F_DIR / "split_manifest.json").read_text(encoding="utf-8"))
    results = _results()
    assert manifest["mission"] == "mission_f"
    assert manifest["seed"] == mf_split.DEFAULT_SEED == re_mod.DEFAULT_SEED == 20261219
    assert mf_split.DEFAULT_MANIFEST == MISSION_F_DIR / "split_manifest.json"
    assert re_mod.DEFAULT_THRESHOLD == 0.80
    assert "speaker" in manifest["rule"] and "noise seeds" in manifest["rule"]
    mf_split.check_no_leakage(manifest)
    assert set(manifest["speakers_dev"]).isdisjoint(manifest["speakers_heldout"])
    assert set(map(json.dumps, manifest["tts_engines_dev"])).isdisjoint(
        set(map(json.dumps, manifest["tts_engines_heldout"]))
    )
    dev_carriers = [
        text
        for values in manifest["carrier_templates_dev"].values()
        for text in values
    ]
    held_carriers = [
        text
        for values in manifest["carrier_templates_heldout"].values()
        for text in values
    ]
    assert set(dev_carriers).isdisjoint(held_carriers)
    assert manifest["noise_seed_ranges"]["dev"][1] < manifest["noise_seed_ranges"]["heldout"][0]

    regenerated = mf_split.build_manifest(seed=manifest["seed"])

    def norm(value):
        return json.loads(json.dumps(value, ensure_ascii=False))

    for key in (
        "mission", "seed", "rule", "speakers_dev", "speakers_heldout",
        "tts_engines_dev", "tts_engines_heldout",
        "carrier_templates_dev", "carrier_templates_heldout",
        "noise_seed_ranges",
    ):
        assert norm(regenerated[key]) == norm(manifest[key]), key
    assert results["leakage_check"]["manifest_sha256"] == _manifest_sha256()
    for version in ("baseline", "final"):
        for split in ("dev", "heldout"):
            assert results[version][split]["leakage_check"]["manifest_sha256"] == _manifest_sha256()
            assert results[version][split]["manifest_sha256"]


def test_check_facts_job0_validator_passes_on_committed_evidence():
    result = cf_mod.validate(ROOT)
    assert result["passed"] is True, result["errors"]
    assert result["fact_ids"] == [f"F{i}" for i in range(1, 9)]
    assert result["directions"] == ["A", "B", "C"]
    assert result["citations_checked"] >= 8
    assert set(result["verdicts"].values()) == {"held"}


def test_check_facts_job0_rejects_corrupted_facts_and_missing_direction(tmp_path):
    good = cf_mod.validate(ROOT)
    assert good["passed"] is True, good["errors"]

    facts_path = MISSION_F_DIR / "results" / "facts_job0.json"
    corrupted = json.loads(facts_path.read_text(encoding="utf-8"))
    f5 = next(item for item in corrupted["facts"] if item["id"] == "F5")
    f5["commands"] = []
    f5["output"] = f5["output"].replace("tiny 6/32", "tiny 20/32")
    bad_facts = tmp_path / "corrupted_facts_job0.json"
    bad_facts.write_text(json.dumps(corrupted, ensure_ascii=False), encoding="utf-8")
    bad_result = cf_mod.validate(ROOT, facts_json_path=bad_facts)
    assert bad_result["passed"] is False
    bad_errors = "\n".join(bad_result["errors"])
    assert "F5: commands must be a non-empty list" in bad_errors
    assert "F5" in bad_errors and ("recall" in bad_errors or "tiny < small" in bad_errors)

    wrong_verdict = json.loads(facts_path.read_text(encoding="utf-8"))
    f3 = next(item for item in wrong_verdict["facts"] if item["id"] == "F3")
    f3["verdict"] = "overturned"
    bad_verdict_path = tmp_path / "wrong_verdict_facts_job0.json"
    bad_verdict_path.write_text(
        json.dumps(wrong_verdict, ensure_ascii=False), encoding="utf-8"
    )
    verdict_result = cf_mod.validate(ROOT, facts_json_path=bad_verdict_path)
    assert verdict_result["passed"] is False
    verdict_errors = "\n".join(verdict_result["errors"])
    assert "disagrees with markdown verdict" in verdict_errors
    assert "not reflected in REPORT.md plan/chosen-direction section" in verdict_errors

    report = _markdown("REPORT.md")
    lines = report.splitlines()
    filtered = [line for line in lines if not line.startswith("| B —")]
    assert len(filtered) == len(lines) - 1
    bad_report = tmp_path / "report_missing_direction_B.md"
    bad_report.write_text("\n".join(filtered) + "\n", encoding="utf-8")
    report_result = cf_mod.validate(ROOT, report_path=bad_report)
    assert report_result["passed"] is False
    assert any(
        "direction table missing row B" in error
        for error in report_result["errors"]
    ), report_result["errors"]


def test_report_limitations_attribution_and_direction_table_have_required_content():
    report = _markdown("REPORT.md")
    match = re.search(
        r"^#{1,3}\s+.*Limitations and attribution.*\n(.*?)(?=^#{1,3}\s+|\Z)",
        report,
        re.M | re.S | re.I,
    )
    assert match, "REPORT.md must have a Limitations and attribution section"
    section = match.group(0)
    normalized = " ".join(section.split()).lower()
    assert len(normalized.split()) >= 50, "limitations paragraph is too thin"
    for phrase in (
        "predominantly",
        "model-size",
        "tiny-to-small",
        "matcher side contributed no measured recall gain",
        "absolute recall remains low",
        "paired-bootstrap gate",
        "modest",
        "0.033333",
        "0.075",
    ):
        assert phrase in normalized, phrase

    rows, errors = cf_mod._parse_direction_table(report)
    assert errors == [], errors
    assert set(rows) == {"A", "B", "C"}
    for letter, row in rows.items():
        assert row["direction"].strip()
        assert row["decision"].strip()
        assert row["evidence"].strip()
        assert len(row["reason"].strip()) >= 20
        assert cf_mod.CITATION_RE.search(row["evidence"]), (letter, row["evidence"])
    assert "chosen" in rows["A"]["decision"].lower()
    assert "rejected" in rows["B"]["decision"].lower()
    assert "rejected" in rows["C"]["decision"].lower()


def test_lkg_matcher_provenance_meta_hash_body_and_base_tree_limitation():
    lkg_path = MISSION_F_DIR / "lkg_matcher.py"
    raw = lkg_path.read_bytes()
    meta = _results()["meta"]
    assert meta["lkg_matcher"] == "eval/mission_f/lkg_matcher.py"
    assert meta["lkg_matcher_sha256"] == hashlib.sha256(raw).hexdigest()
    marker = b"# --- VERBATIM LKG MATCHER BELOW ---\n"
    assert marker in raw
    header, body = raw.split(marker, 1)
    assert hashlib.sha256(body).hexdigest() == meta["lkg_matcher_source_sha256"]
    assert meta["lkg_matcher_source_sha256"] in header.decode("utf-8", "replace")
    frozen = json.loads((MISSION_F_DIR / "frozen_hashes.json").read_text(encoding="utf-8"))
    base_sha = frozen["authorized_changes"]["audio_whisper/matcher.py"]["base_sha256"]
    assert base_sha == meta["lkg_matcher_source_sha256"]

    base_candidates: list[Path] = []
    base_root = os.environ.get("MISSION_F_LKG_BASE_ROOT")
    if base_root:
        base_candidates = [
            Path(base_root) / "audio_whisper" / "matcher.py",
            Path(base_root) / "audio-whisper" / "audio_whisper" / "matcher.py",
        ]
    available = [path for path in base_candidates if path.is_file()]
    report = _markdown("REPORT.md")
    if available:
        assert body == available[0].read_bytes()
    else:
        low = report.lower()
        assert "verbatim" in low and "lkg_matcher.py" in low
        assert "sha256" in low and meta["lkg_matcher_sha256"] in report
        assert "not present" in low and "source-only worktree" in low
