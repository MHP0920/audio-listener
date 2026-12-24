#!/usr/bin/env python3
"""Re-runnable validator binding Mission F JOB 0 facts and bottleneck evidence.

This validator is intentionally fast (no audio/model work).  It checks the
committed machine-readable facts record (``results/facts_job0.json``) against
the human-readable record (``facts_job0.md``) and ``REPORT.md``:

* all eight facts F1-F8 exist with non-empty command lists, recorded output
  fragments, explicit verdicts in {held, overturned, blocked} with justification,
  and mappings to REPORT/README sections that consume them;
* JSON and markdown agree on fact ids and verdicts;
* every cited repo path/line resolves inside the source tree;
* any overturned/blocked fact is reflected in the plan/chosen-direction section;
* recorded numeric outputs are internally self-consistent (F5 model ordering,
  F6/F7 precision/recall/F1/FP-hour arithmetic, F8 sample-size formula);
* REPORT.md carries the required "Limitations and attribution" paragraph, the
  vendored LKG matcher provenance/limitation statement, and the machine-checkable
  direction A/B/C table.

Run directly::

    python eval/mission_f/check_facts_job0.py
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
EXPECTED_IDS = [f"F{i}" for i in range(1, 9)]
VALID_VERDICTS = {"held", "overturned", "blocked"}
CITATION_RE = re.compile(
    r"((?:docs|eval|audio_whisper|tests|records|scripts)/[A-Za-z0-9_./-]+\.(?:py|md))"
    r":((?:[0-9]+(?:-[0-9]+)?)(?:,[0-9]+(?:-[0-9]+)?)*)"
)
REPO_FILE_RE = re.compile(
    r"(?<![\w./-])((?:docs|eval|audio_whisper|tests|records|scripts)/"
    r"[A-Za-z0-9_./-]+\.(?:py|md))"
)


def _read_text(path: Path, errors: list[str], label: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except Exception as exc:  # pragma: no cover - exercised via corrupt test
        errors.append(f"{label}: cannot read {path}: {exc}")
        return ""


def _read_json(path: Path, errors: list[str], label: str) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"{label}: cannot parse JSON {path}: {exc}")
        return {}
    if not isinstance(raw, dict):
        errors.append(f"{label}: expected top-level object in {path}")
        return {}
    return raw


def _heading_exists(path: Path, heading: str) -> bool:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return False
    return any(
        re.match(r"^#{1,6}\s+" + re.escape(heading.strip()) + r"\s*$", line)
        for line in lines
    )


def _validate_citations(text: str, root: Path, errors: list[str], label: str) -> int:
    checked = 0
    for rel, spec in CITATION_RE.findall(text):
        checked += 1
        candidate = (root / rel).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError:
            errors.append(f"{label}: citation escapes tree: {rel}:{spec}")
            continue
        if not candidate.is_file():
            errors.append(f"{label}: cited repo path missing: {rel}:{spec}")
            continue
        n_lines = len(candidate.read_text(encoding="utf-8").splitlines())
        for part in spec.split(","):
            start_text, _, end_text = part.partition("-")
            start = int(start_text)
            end = int(end_text) if end_text else start
            if not (1 <= start <= end <= n_lines):
                errors.append(
                    f"{label}: citation line out of range: {rel}:{part} (file has {n_lines})"
                )
    for rel in REPO_FILE_RE.findall(text):
        candidate = (root / rel).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError:
            errors.append(f"{label}: cited repo path escapes tree: {rel}")
            continue
        if not candidate.is_file():
            errors.append(f"{label}: cited repo path missing: {rel}")
    return checked


def _fact_sections_md(md: str) -> dict[str, str]:
    pattern = re.compile(r"^## (F\d+) — .*?(?=^## |\Z)", re.M | re.S)
    return {m.group(1): m.group(0) for m in pattern.finditer(md)}


def _section_by_heading(report: str, heading: str) -> str:
    pattern = re.compile(
        rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", re.M | re.S
    )
    match = pattern.search(report)
    return match.group(0) if match else ""


def _plan_or_chosen_sections(report: str) -> str:
    pieces = [_section_by_heading(report, "2. Directions and trade-offs")]
    heading_pattern = re.compile(
        r"^(#{1,3})\s+(.*?(?:plan|chosen|direction).*?)$", re.M | re.I
    )
    for match in heading_pattern.finditer(report):
        start = match.start()
        level = len(match.group(1))
        rest = report[match.end():]
        stop = re.search(rf"^#{{1,{level}}}\s+", rest, re.M)
        pieces.append(report[start: match.end() + (stop.start() if stop else len(rest))])
    return "\n".join(pieces)


def _limitations_section(report: str) -> str:
    match = re.search(
        r"^(#{1,3})\s+.*Limitations and attribution.*\n(.*?)(?=^#{1,3}\s+|\Z)",
        report,
        re.M | re.S | re.I,
    )
    return match.group(0) if match else ""


def _parse_direction_table(report: str) -> tuple[dict[str, dict[str, str]], list[str]]:
    errors: list[str] = []
    lines = report.splitlines()
    header_idx = None
    columns: list[str] = []
    for idx, line in enumerate(lines):
        if not line.strip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        joined = " ".join(cells).lower()
        if "direction" in joined and "decision" in joined and "evidence" in joined and "reason" in joined:
            header_idx = idx
            columns = [cell.lower() for cell in cells]
            break
    if header_idx is None:
        errors.append("REPORT.md: missing machine-checkable direction table header")
        return {}, errors

    def col_index(*names: str) -> int | None:
        for i, name in enumerate(columns):
            if any(token in name for token in names):
                return i
        return None

    idx_direction = col_index("direction")
    idx_decision = col_index("decision")
    idx_evidence = col_index("evidence", "cited")
    idx_reason = col_index("reason", "rejection")
    if None in (idx_direction, idx_decision, idx_evidence, idx_reason):
        errors.append("REPORT.md: direction table missing required columns")
        return {}, errors

    rows: dict[str, dict[str, str]] = {}
    for line in lines[header_idx + 1:]:
        if not line.strip().startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells if cell):
            continue
        if len(cells) < len(columns):
            errors.append(f"REPORT.md: malformed direction table row: {line!r}")
            continue
        match = re.match(r"\**([ABC])\b", cells[idx_direction])
        if not match:
            continue
        letter = match.group(1)
        rows[letter] = {
            "direction": cells[idx_direction],
            "decision": cells[idx_decision],
            "evidence": cells[idx_evidence],
            "reason": cells[idx_reason],
        }
    for letter in ("A", "B", "C"):
        row = rows.get(letter)
        if row is None:
            errors.append(f"REPORT.md: direction table missing row {letter}")
            continue
        decision = row["decision"].lower()
        if letter == "A":
            if "chosen" not in decision:
                errors.append("REPORT.md: direction A row must be marked CHOSEN")
        elif "rejected" not in decision:
            errors.append(f"REPORT.md: direction {letter} row must be marked rejected")
        if not row["evidence"].strip():
            errors.append(f"REPORT.md: direction {letter} row has empty cited evidence")
        elif not CITATION_RE.search(row["evidence"]):
            errors.append(
                f"REPORT.md: direction {letter} row evidence lacks a repo file:line citation"
            )
        if len(row["reason"].strip()) < 20:
            errors.append(f"REPORT.md: direction {letter} row rejection reason is empty/too short")
    return rows, errors


def _lines_contain(root: Path, rel: str, start: int, end: int, tokens: Sequence[str], errors: list[str]) -> None:
    path = root / rel
    if not path.is_file():
        errors.append(f"bottleneck evidence source missing: {rel}")
        return
    lines = path.read_text(encoding="utf-8").splitlines()
    if start < 1 or end > len(lines) or start > end:
        errors.append(f"bottleneck evidence citation out of range: {rel}:{start}-{end}")
        return
    text = "\n".join(lines[start - 1:end])
    for token in tokens:
        if token not in text:
            errors.append(
                f"bottleneck evidence citation {rel}:{start}-{end} lacks expected token {token!r}"
            )


def _validate_bottleneck_evidence_sources(root: Path, errors: list[str]) -> None:
    _lines_contain(
        root, "docs/REPORT_v6.md", 82, 91,
        ("0.055556", "0.083333", "cô gái", "0.222222"), errors,
    )
    _lines_contain(root, "docs/REPORT_v6.md", 92, 98, ("[0.0, 0.0909]",), errors)
    _lines_contain(root, "docs/REPORT_v6.md", 110, 114, ("0.000000", "22.561367"), errors)
    _lines_contain(root, "audio_whisper/transcriber.py", 15, 15, ("large-v3-turbo-ct2",), errors)
    _lines_contain(
        root, "eval/mission_e/run_eval.py", 66, 109,
        ("faster-whisper-tiny", "CPU faster-whisper backend"), errors,
    )
    _lines_contain(root, "audio_whisper/denoise.py", 7, 7, ("DENOISE_DEFAULT = False",), errors)
    _lines_contain(
        root, "audio_whisper/denoise.py", 32, 43,
        ("def load_denoiser", "def apply_denoise"), errors,
    )


def _validate_measured_table(report: str, results_path: Path, errors: list[str]) -> int:
    try:
        results = json.loads(results_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"results JSON unavailable for measured table check: {exc}")
        return 0
    rows = [
        line for line in report.splitlines()
        if line.startswith("|")
        and ("LKG tiny baseline" in line or "final small" in line)
    ]
    expectations = (
        ("dev", "baseline", "LKG tiny baseline"),
        ("dev", "final", "final small"),
        ("held-out", "baseline", "LKG tiny baseline"),
        ("held-out", "final", "final small"),
    )
    checked = 0
    if len(rows) != len(expectations):
        errors.append(
            f"REPORT.md measured table: expected {len(expectations)} baseline/final rows, got {len(rows)}"
        )
    for split_label, version, label in expectations:
        split_key = "heldout" if split_label == "held-out" else split_label
        matching = [
            row for row in rows
            if row.startswith(f"| {split_label} |") and label in row
        ]
        if len(matching) != 1:
            errors.append(
                "REPORT.md measured table: expected one row for "
                f"{split_label}/{version}/{label}, got {len(matching)}"
            )
            continue
        row = matching[0]
        block = results.get(version, {}).get(split_key)
        if not isinstance(block, dict):
            errors.append(f"results JSON missing {version}/{split_key} block")
            continue
        try:
            recall_ci = block["bootstrap"]["recall_ci95"]
            f1_ci = block["bootstrap"]["f1_ci95"]
            required = (
                f"{block['tp']}/{block['expected_total']}",
                f"| {block['fp']} |",
                f"{block['precision']:.3f}",
                f"{block['recall']:.6f}",
                f"{block['f1']:.6f}",
                f"{block['keyword_free_hours']:.1f} h",
                f"[{recall_ci[0]:.6f}, {recall_ci[1]:.6f}]",
                f"[{f1_ci[0]:.6f}, {f1_ci[1]:.6f}]",
                f"{block['fp_per_hour']:.1f} [",
            )
        except Exception as exc:
            errors.append(f"results JSON {version}/{split_key} incomplete: {exc}")
            continue
        for token in required:
            if token not in row:
                errors.append(
                    f"REPORT.md measured table row {split_label}/{version} "
                    f"disagrees with results JSON: missing {token!r}"
                )
        checked += 1
    return checked


def _check_numeric_self_consistency(by_id: Mapping[str, Mapping[str, Any]], errors: list[str]) -> None:
    def approx(actual: float, expected: float, tol: float = 1e-5) -> bool:
        return abs(float(actual) - float(expected)) <= tol

    f5 = str(by_id.get("F5", {}).get("output", ""))
    match = re.search(
        r"tiny (\d+)/(\d+) recall=([0-9.]+) fp=(\d+).*?"
        r"small (\d+)/(\d+) recall=([0-9.]+) fp=(\d+).*?"
        r"turbo (\d+)/(\d+) recall=([0-9.]+) fp=(\d+)",
        f5,
    )
    if not match:
        errors.append("F5: cannot parse tiny/small/turbo counts from recorded output")
    else:
        tiny, tiny_denom = int(match.group(1)), int(match.group(2))
        small, small_denom = int(match.group(5)), int(match.group(6))
        turbo, turbo_denom = int(match.group(9)), int(match.group(10))
        denoms = (tiny_denom, small_denom, turbo_denom)
        recalls = (match.group(3), match.group(7), match.group(11))
        fps = (int(match.group(4)), int(match.group(8)), int(match.group(12)))
        if denoms != (32, 32, 32):
            errors.append(f"F5: expected denominator 32 for all models, got {denoms}")
        if not (tiny < small < turbo):
            errors.append(f"F5: expected tiny < small < turbo counts, got {tiny}/{small}/{turbo}")
        for label, count, denom, recall in zip(("tiny", "small", "turbo"), (tiny, small, turbo), denoms, recalls):
            if not approx(float(recall), count / denom):
                errors.append(f"F5: {label} recall {recall} does not match {count}/{denom}")
        if any(fp != 0 for fp in fps):
            errors.append(f"F5: expected fp=0 for all models, got {fps}")

    f6 = str(by_id.get("F6", {}).get("output", ""))
    f6_patterns = (
        ("baseline", r"baseline tiny: tp=(\d+)/120 fp=(\d+) precision=([0-9.]+) recall=([0-9.]+) F1=([0-9.]+)"),
        ("hotwords", r"hotwords ON .*?: tp=(\d+) fp=(\d+) precision=([0-9.]+) recall=([0-9.]+) F1=([0-9.]+).*?fp_keyword_free=(\d+)/0\.5h -> ([0-9.]+) FP/h"),
        ("initial_prompt", r"initial_prompt ON .*?: tp=(\d+) fp=(\d+) precision=([0-9.]+) recall=([0-9.]+) F1=([0-9.]+).*?fp_keyword_free=(\d+) -> ([0-9.]+) FP/h"),
        ("both", r"both ON: tp=(\d+) fp=(\d+) precision=([0-9.]+) recall=([0-9.]+) F1=([0-9.]+) fp_keyword_free=(\d+) -> ([0-9.]+) FP/h"),
    )
    for label, pattern in f6_patterns:
        m = re.search(pattern, f6, re.S)
        if not m:
            errors.append(f"F6: cannot parse {label} metrics from recorded output")
            continue
        tp, fp = int(m.group(1)), int(m.group(2))
        prec, rec, f1 = float(m.group(3)), float(m.group(4)), float(m.group(5))
        if not approx(rec, tp / 120.0):
            errors.append(f"F6 {label}: recall {rec} != {tp}/120")
        if not approx(prec, tp / (tp + fp)):
            errors.append(f"F6 {label}: precision {prec} != {tp}/({tp}+{fp})")
        expected_f1 = 2 * tp / (tp + fp + 120)
        if not approx(f1, expected_f1):
            errors.append(f"F6 {label}: F1 {f1} != {expected_f1:.6f}")
        if label != "baseline":
            kw_fp, fp_hour = int(m.group(6)), float(m.group(7))
            if not approx(fp_hour, kw_fp / 0.5, tol=1e-3):
                errors.append(f"F6 {label}: FP/hour {fp_hour} != {kw_fp}/0.5h")
    for token in ("tp=6", "tp=23", "tp=31", "tp=62", "fp_keyword_free=32", "fp_keyword_free=35", "fp_keyword_free=85"):
        if token not in f6:
            errors.append(f"F6: missing expected recorded token {token}")
    if "fp_keyword_free=0" not in f6:
        errors.append("F6: missing baseline fp_keyword_free=0 record")

    f7 = str(by_id.get("F7", {}).get("output", ""))
    f7_patterns = (
        ("OFF", r"Proxy OFF: tp=(\d+)/120 fp=(\d+) kwfree_fp=(\d+) precision=([0-9.]+) recall=([0-9.]+) F1=([0-9.]+) FP/h=([0-9]+(?:\.[0-9]+)?)"),
        ("ON", r"Proxy ON: tp=(\d+)/120 fp=(\d+) kwfree_fp=(\d+) precision=([0-9.]+) recall=([0-9.]+) F1=([0-9.]+) FP/h=([0-9]+(?:\.[0-9]+)?)"),
    )
    for label, pattern in f7_patterns:
        m = re.search(pattern, f7)
        if not m:
            errors.append(f"F7: cannot parse Proxy {label} metrics from recorded output")
            continue
        tp, fp, kwfp = int(m.group(1)), int(m.group(2)), int(m.group(3))
        prec, rec, f1, fph = (float(m.group(i)) for i in range(4, 8))
        if not approx(rec, tp / 120.0):
            errors.append(f"F7 {label}: recall {rec} != {tp}/120")
        if not approx(prec, tp / (tp + fp)):
            errors.append(f"F7 {label}: precision {prec} != {tp}/({tp}+{fp})")
        if not approx(f1, 2 * tp / (tp + fp + 120)):
            errors.append(f"F7 {label}: F1 {f1} inconsistent with tp/fp/120")
        if not approx(fph, kwfp / 0.5, tol=1e-3):
            errors.append(f"F7 {label}: FP/hour {fph} != {kwfp}/0.5h")

    f8 = str(by_id.get("F8", {}).get("output", ""))
    for token in ("n=246", "n=381", "1143"):
        if token not in f8:
            errors.append(f"F8: missing recorded sample-size token {token}")
    expected_n = {
        "p=0.2": math.ceil(1.96 ** 2 * 0.2 * 0.8 / 0.05 ** 2),
        "p=0.45": math.ceil(1.96 ** 2 * 0.45 * 0.55 / 0.05 ** 2),
    }
    if f"n={expected_n['p=0.2']}" not in f8 or f"n={expected_n['p=0.45']}" not in f8:
        errors.append(f"F8: recorded sample sizes disagree with formula {expected_n}")
    if f"n_per_class={expected_n['p=0.45']}" not in f8 or "1143" not in f8:
        errors.append("F8: 3-target total 1143 does not match 3*381")


def validate(
    root: str | Path | None = None,
    *,
    facts_json_path: str | Path | None = None,
    facts_md_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> dict[str, object]:
    root_path = Path(root) if root is not None else PROJECT_ROOT
    mission_dir = root_path / "eval" / "mission_f"
    json_path = Path(facts_json_path) if facts_json_path else mission_dir / "results" / "facts_job0.json"
    md_path = Path(facts_md_path) if facts_md_path else mission_dir / "facts_job0.md"
    report_file = Path(report_path) if report_path else mission_dir / "REPORT.md"
    errors: list[str] = []

    facts = _read_json(json_path, errors, "facts_job0.json")
    md = _read_text(md_path, errors, "facts_job0.md")
    report = _read_text(report_file, errors, "REPORT.md")

    if facts:
        if facts.get("mission") != "mission_f":
            errors.append("facts_job0.json: mission must be mission_f")
        if not str(facts.get("base_lkg", "")).strip():
            errors.append("facts_job0.json: base_lkg missing")
    entries = facts.get("facts") if isinstance(facts.get("facts"), list) else []
    if not isinstance(entries, list) or not entries:
        errors.append("facts_job0.json: facts list missing/empty")
        entries = []
    ids = [str(item.get("id")) for item in entries if isinstance(item, dict)]
    if ids != EXPECTED_IDS:
        errors.append(f"facts_job0.json: expected fact ids {EXPECTED_IDS}, got {ids}")
    by_id: dict[str, Mapping[str, Any]] = {
        str(item.get("id")): item for item in entries if isinstance(item, dict)
    }

    md_sections = _fact_sections_md(md)
    if sorted(md_sections) != sorted(EXPECTED_IDS):
        errors.append(
            f"facts_job0.md: expected fact sections {EXPECTED_IDS}, got {sorted(md_sections)}"
        )

    for fid in EXPECTED_IDS:
        item = by_id.get(fid)
        if item is None:
            continue
        commands = item.get("commands")
        if not isinstance(commands, list) or not commands or not all(
            isinstance(command, str) and command.strip() for command in commands
        ):
            errors.append(f"{fid}: commands must be a non-empty list of non-empty strings")
        command_legacy = item.get("command")
        if not isinstance(command_legacy, str) or not command_legacy.strip():
            errors.append(f"{fid}: command text missing")
        elif isinstance(commands, list) and commands and command_legacy.strip() not in "\n".join(commands):
            errors.append(f"{fid}: command text is not recorded in commands list")
        output = item.get("output")
        if not isinstance(output, str) or len(output.strip()) < 20:
            errors.append(f"{fid}: recorded output fragment missing/too short")
        verdict = item.get("verdict")
        if verdict not in VALID_VERDICTS:
            errors.append(f"{fid}: verdict must be one of {sorted(VALID_VERDICTS)}, got {verdict!r}")
        justification = item.get("justification")
        if not isinstance(justification, str) or not justification.strip():
            errors.append(f"{fid}: justification missing")
        consumed_by = item.get("consumed_by")
        if not isinstance(consumed_by, list) or not consumed_by:
            errors.append(f"{fid}: consumed_by must map to at least one report/README section")
        else:
            for ref in consumed_by:
                if not isinstance(ref, str) or "::" not in ref:
                    errors.append(f"{fid}: malformed consumed_by reference {ref!r}")
                    continue
                rel_file, heading = ref.split("::", 1)
                target = (mission_dir / rel_file).resolve()
                try:
                    target.relative_to(root_path.resolve())
                except ValueError:
                    errors.append(f"{fid}: consumed_by escapes tree: {ref}")
                    continue
                if not target.is_file():
                    errors.append(f"{fid}: consumed_by file missing: {rel_file}")
                elif not _heading_exists(target, heading):
                    errors.append(f"{fid}: consumed_by heading missing in {rel_file}: {heading!r}")

        section = md_sections.get(fid)
        if section is None:
            errors.append(f"{fid}: missing section in facts_job0.md")
        else:
            if "Command" not in section:
                errors.append(f"{fid}: facts_job0.md section missing Command")
            if "Output" not in section and "Evidence" not in section:
                errors.append(f"{fid}: facts_job0.md section missing Output/Evidence")
            verdict_match = re.search(r"Verdict:\s*\*\*([A-Za-z_-]+)", section)
            if not verdict_match:
                errors.append(f"{fid}: facts_job0.md section missing explicit Verdict")
            elif verdict_match.group(1).lower() != str(verdict).lower():
                errors.append(
                    f"{fid}: JSON verdict {verdict!r} disagrees with markdown verdict "
                    f"{verdict_match.group(1)!r}"
                )

        evidence_path = item.get("evidence_path")
        if not isinstance(evidence_path, str) or not evidence_path.strip():
            errors.append(f"{fid}: evidence_path missing")
        elif not CITATION_RE.search(evidence_path):
            # Facts whose raw evidence lives only in scratch may cite REPORT via consumed_by;
            # still require at least a non-scratch provenance string above.
            pass

    # Validate all repo citations in the three committed artifacts.
    citations_checked = 0
    for label, text in (
        ("facts_job0.json evidence", "\n".join(str(item.get("evidence_path", "")) for item in by_id.values())),
        ("facts_job0.md", md),
        ("REPORT.md", report),
    ):
        citations_checked += _validate_citations(text, root_path, errors, label)

    # Any overturned/blocked fact must be reflected in the plan/chosen-direction section.
    plan_chosen = _plan_or_chosen_sections(report)
    for fid, item in by_id.items():
        verdict = item.get("verdict")
        if verdict in ("overturned", "blocked"):
            if not re.search(rf"(?<![A-Za-z0-9]){re.escape(fid)}(?![A-Za-z0-9])", plan_chosen):
                errors.append(
                    f"{fid}: verdict {verdict!r} is not reflected in REPORT.md plan/chosen-direction section"
                )

    # Recorded numeric outputs must be internally self-consistent and the
    # markdown record must agree with the JSON-recorded numbers.
    _check_numeric_self_consistency(by_id, errors)
    numeric_anchors = {
        "F5": ("0.1875", "0.3125", "0.4375"),
        "F6": ("tp=23", "tp=31", "tp=62", "64", "70", "170"),
        "F7": ("0.095238", "0.09375", "4.0", "DeepFilterNet"),
        "F8": ("246", "381", "1143"),
    }
    for fid, anchors in numeric_anchors.items():
        output_text = str(by_id.get(fid, {}).get("output", ""))
        section_text = md_sections.get(fid, "")
        for token in anchors:
            if token not in output_text:
                errors.append(f"{fid}: JSON output missing recorded number anchor {token!r}")
            if token not in section_text:
                errors.append(f"{fid}: facts_job0.md disagrees with JSON number anchor {token!r}")

    # Required honest limitations/attribution paragraph in REPORT.md.
    limitations = _limitations_section(report)
    if not limitations:
        errors.append("REPORT.md: missing 'Limitations and attribution' section")
    else:
        low = limitations.lower()
        required_limitation_tokens = (
            "predominantly",
            "model-size",
            "tiny",
            "small",
            "matcher",
            "no measured",
            "absolute recall remains low",
            "0.033",
            "0.075",
            "3.3",
            "7.5",
            "paired-bootstrap",
            "modest",
        )
        for token in required_limitation_tokens:
            if token not in low:
                errors.append(
                    f"REPORT.md Limitations and attribution: missing required token {token!r}"
                )

    # Vendored LKG matcher provenance confirmation and base-tree limitation.
    report_low = report.lower()
    for token in ("lkg_matcher.py", "verbatim", "sha256"):
        if token not in report_low:
            errors.append(f"REPORT.md: missing LKG matcher provenance token {token!r}")
    meta_hash = ""
    results_path = mission_dir / "results" / "baseline_and_final.json"
    try:
        meta_hash = str(json.loads(results_path.read_text(encoding="utf-8"))["meta"]["lkg_matcher_sha256"])
    except Exception as exc:
        errors.append(f"results meta unavailable for provenance check: {exc}")
    if meta_hash and meta_hash not in report:
        errors.append("REPORT.md: does not record the actual meta.lkg_matcher_sha256 value")
    for token in ("not present", "source-only worktree"):
        if token not in report_low:
            errors.append(
                f"REPORT.md: must state the base-tree limitation for verbatim LKG matcher comparison ({token!r})"
            )

    rows, table_errors = _parse_direction_table(report)
    errors.extend(table_errors)
    # Each direction row's evidence must resolve through the global citation check.
    for letter, row in rows.items():
        _validate_citations(row.get("evidence", ""), root_path, errors, f"REPORT.md direction {letter}")

    _validate_bottleneck_evidence_sources(root_path, errors)
    measured_rows = _validate_measured_table(
        report, results_path, errors
    )

    return {
        "passed": not errors,
        "errors": errors,
        "fact_ids": ids,
        "verdicts": {fid: item.get("verdict") for fid, item in by_id.items()},
        "citations_checked": citations_checked,
        "directions": sorted(rows),
        "measured_table_rows": measured_rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Mission F JOB 0 facts and evidence bindings")
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--facts-json", default=None)
    parser.add_argument("--facts-md", default=None)
    parser.add_argument("--report", default=None)
    args = parser.parse_args(argv)
    result = validate(
        args.root,
        facts_json_path=args.facts_json,
        facts_md_path=args.facts_md,
        report_path=args.report,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
