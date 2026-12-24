"""Bound automated checks for Mission F acceptance criteria.

These are the real, non-mock regression checks for the two evidence criteria
that the final review requires to be traceable to passing controller checks:

* ``facts_verified_job0``: JOB 0 facts (F1-F8) were recorded with real commands,
  outputs and verdicts before code changes and are reflected in the plan.
* ``bottleneck_evidence``: REPORT.md cites resolvable repo evidence for the
  bottleneck analysis, its directions/trade-offs/rejections are present, and
  the measured baseline/final table still matches the committed results JSON.

They also cover the audit note that ``find_model_path`` must not search another
job's scratch directory.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MISSION_F_DIR = ROOT / "eval" / "mission_f"
if str(MISSION_F_DIR) not in sys.path:
    sys.path.insert(0, str(MISSION_F_DIR))


def _load_module(name: str, filename: str):
    path = MISSION_F_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


re_mod = _load_module("mission_f_run_eval_review_checks", "run_eval.py")
cf_mod = _load_module("mission_f_check_facts_review_checks", "check_facts_job0.py")


def _load_json(name: str) -> dict:
    return json.loads((MISSION_F_DIR / name).read_text(encoding="utf-8"))


def test_facts_verified_job0_real_validator_and_mutation_rejection(tmp_path):
    good = cf_mod.validate(ROOT)
    assert good["passed"] is True, good["errors"]
    assert good["fact_ids"] == [f"F{i}" for i in range(1, 9)]
    assert set(good["verdicts"].values()) == {"held"}

    facts = _load_json("results/facts_job0.json")
    assert facts["base_lkg"] == re_mod.BASE_LKG_SHA
    for item in facts["facts"]:
        assert item["commands"], item["id"]
        assert item["command"].strip(), item["id"]
        assert len(item["output"].strip()) >= 40, item["id"]
        assert len(item["command"].strip()) >= 15, item["id"]

    broken = json.loads(json.dumps(facts))
    broken["facts"][0]["commands"] = []
    broken["facts"][0]["command"] = ""
    bad_facts = tmp_path / "broken_facts_job0.json"
    bad_facts.write_text(json.dumps(broken, ensure_ascii=False), encoding="utf-8")
    bad = cf_mod.validate(ROOT, facts_json_path=bad_facts)
    assert bad["passed"] is False
    errors = "\n".join(bad["errors"])
    assert "F1: commands must be a non-empty list" in errors
    assert "F1: command text missing" in errors


def test_bottleneck_evidence_real_validator_and_table_mutation_rejection(tmp_path):
    good = cf_mod.validate(ROOT)
    assert good["passed"] is True, good["errors"]
    assert good["directions"] == ["A", "B", "C"]
    assert good["citations_checked"] >= 8
    assert good["measured_table_rows"] == 4

    report = (MISSION_F_DIR / "REPORT.md").read_text(encoding="utf-8")
    line = next(
        row for row in report.splitlines()
        if row.startswith("| held-out | final small")
    )
    assert "0.139535" in line
    tampered = report.replace(line, line.replace("0.139535", "0.999999"), 1)
    bad_report = tmp_path / "report_tampered_table.md"
    bad_report.write_text(tampered, encoding="utf-8")
    bad = cf_mod.validate(ROOT, report_path=bad_report)
    assert bad["passed"] is False
    assert any("disagrees with results JSON" in error for error in bad["errors"]), bad["errors"]

    bad_citation_report = report.replace("docs/REPORT_v6.md:82-91", "docs/REPORT_v6.md:999-1000")
    assert bad_citation_report != report
    cite_path = tmp_path / "report_bad_citation.md"
    cite_path.write_text(bad_citation_report, encoding="utf-8")
    cite_result = cf_mod.validate(ROOT, report_path=cite_path)
    assert cite_result["passed"] is False
    assert any("citation line out of range" in error for error in cite_result["errors"])


def test_find_model_path_searches_only_explicit_reproducible_roots(tmp_path, monkeypatch):
    scratch = tmp_path / "job_scratch"
    agentos_scratch = tmp_path / "agentos_scratch"
    model_hub = tmp_path / "explicit_hub"
    hf_home = tmp_path / "hf_home"
    roots = re_mod.model_search_roots(
        scratch,
        environ={
            "AGENTOS_SCRATCH": str(agentos_scratch),
            "MISSION_F_MODEL_HUB": str(model_hub),
            "HF_HOME": str(hf_home),
        },
    )
    assert roots == [
        scratch / "models_hf" / "hub",
        agentos_scratch / "models_hf" / "hub",
        model_hub,
        Path("/opt/mission_e_cache/hf/hub"),
        hf_home / "hub",
    ]
    assert all("/srv/agentos/jobs/" not in str(root) for root in roots)

    source = (MISSION_F_DIR / "run_eval.py").read_text(encoding="utf-8")
    assert "/srv/agentos/jobs/" not in source

    snapshot = (
        scratch / "models_hf" / "hub" / "models--Systran--faster-whisper-small"
        / "snapshots" / "local-snapshot"
    )
    snapshot.mkdir(parents=True)
    (snapshot / "model.bin").write_bytes(b"model")
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    for key in (
        "MISSION_F_NEW_MODEL_PATH",
        "MISSION_F_MODEL_HUB",
        "HF_HOME",
        "AGENTOS_SCRATCH",
    ):
        monkeypatch.delenv(key, raising=False)
    assert re_mod.find_model_path("small", scratch=scratch) == str(snapshot)
