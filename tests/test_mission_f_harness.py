"""Mission F eval harness tests: metric math, bootstrap CIs, JSON schema, CLI.

No model download and no real audio fixtures needed (tiny synthetic WAVs).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MISSION_F_DIR = ROOT / "eval" / "mission_f"
if str(MISSION_F_DIR) not in sys.path:
    sys.path.insert(0, str(MISSION_F_DIR))


def _load_run_eval():
    path = MISSION_F_DIR / "run_eval.py"
    spec = importlib.util.spec_from_file_location("mission_f_run_eval_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


re_mod = _load_run_eval()


def test_metric_math_on_tiny_fixture():
    rows = [
        {"id": "a", "duration_s": 10.0, "expected": ["Cao Minh"], "detected": ["Cao Minh"]},
        {"id": "b", "duration_s": 10.0, "expected": ["Thảo Vy"], "detected": ["Cao Minh"]},
        {"id": "c", "duration_s": 20.0, "expected": [], "detected": ["cô gái"]},
    ]
    summary = re_mod.summarize_rows(rows, n_boot=50, seed=7)
    assert summary["expected_total"] == 2
    assert summary["tp"] == 1 and summary["fp"] == 2 and summary["fn"] == 1
    assert summary["precision"] == pytest.approx(1 / 3, abs=1e-6)
    assert summary["recall"] == pytest.approx(0.5, abs=1e-6)
    assert summary["f1"] == pytest.approx(0.4, abs=1e-6)
    assert summary["fp_keyword_free"] == 1
    assert summary["keyword_free_hours"] == pytest.approx(20 / 3600, abs=1e-6)
    assert summary["fp_per_hour"] == pytest.approx(180.0, abs=1e-4)
    per_class = summary["per_class"]
    assert per_class["Cao Minh"]["tp"] == 1
    assert per_class["Cao Minh"]["fp"] == 1
    assert per_class["Thảo Vy"]["expected"] == 1 and per_class["Thảo Vy"]["tp"] == 0
    assert per_class["cô gái"]["fp"] == 1
    ci = summary["bootstrap"]["precision_ci95"]
    assert 0.0 <= ci[0] <= ci[1] <= 1.0
    assert 0.0 <= summary["bootstrap"]["f1_ci95"][0] <= summary["bootstrap"]["f1_ci95"][1] <= 1.0
    assert "keyword_free_fp_per_hour_ci95" in summary["bootstrap"]


def test_comparison_requires_noise_beating_margin_and_fp_not_worse():
    base_rows = [
        {"id": f"c{i}", "duration_s": 5.0, "expected": ["Cao Minh"], "detected": []}
        for i in range(10)
    ] + [
        {"id": f"n{i}", "duration_s": 5.0, "expected": [], "detected": []} for i in range(10)
    ]
    new_rows = [
        {"id": f"c{i}", "duration_s": 5.0, "expected": ["Cao Minh"], "detected": ["Cao Minh"] if i < 7 else []}
        for i in range(10)
    ] + [
        {"id": f"n{i}", "duration_s": 5.0, "expected": [], "detected": []} for i in range(10)
    ]
    base = re_mod.summarize_rows(base_rows, n_boot=100, seed=3)
    new = re_mod.summarize_rows(new_rows, n_boot=100, seed=3)
    comp = re_mod.compute_comparison(base, new, baseline_rows=base_rows, new_rows=new_rows, n_boot=100, seed=3)
    assert comp["f1_gain"] > 0.5
    assert comp["fp_per_hour_not_worse"] is True
    assert comp["paired_f1"]["gain_mean"] > 0.0
    assert comp["paired_f1"]["se"] >= 0.0
    assert comp["required_margin"] >= 0.05
    assert comp["meets_rule"] is True
    same = re_mod.compute_comparison(base, base, baseline_rows=base_rows, new_rows=base_rows, n_boot=100, seed=3)
    assert same["f1_gain"] == 0.0 and same["meets_rule"] is False


def _gate_rows(n_pos, base_det, new_det, base_neg_fp, new_neg_fp, *, duration_s=10.0):
    base_rows = []
    new_rows = []
    for i in range(n_pos):
        expected = ["Cao Minh"]
        base_rows.append({
            "id": f"p{i}", "duration_s": duration_s, "expected": expected,
            "detected": expected if i < base_det else [],
        })
        new_rows.append({
            "id": f"p{i}", "duration_s": duration_s, "expected": expected,
            "detected": expected if i < new_det else [],
        })
    for i in range(n_pos):
        base_rows.append({
            "id": f"n{i}", "duration_s": duration_s, "expected": [],
            "detected": ["Cao Minh"] if i < base_neg_fp else [],
        })
        new_rows.append({
            "id": f"n{i}", "duration_s": duration_s, "expected": [],
            "detected": ["Cao Minh"] if i < new_neg_fp else [],
        })
    return base_rows, new_rows


def test_comparison_fp_gate_rejects_worse_keyword_free_fp():
    base_rows, new_rows = _gate_rows(20, 0, 14, 0, 1)
    base = re_mod.summarize_rows(base_rows, n_boot=100, seed=11)
    new = re_mod.summarize_rows(new_rows, n_boot=100, seed=11)
    assert new["fp_per_hour"] > base["fp_per_hour"]
    comp = re_mod.compute_comparison(
        base, new, baseline_rows=base_rows, new_rows=new_rows, n_boot=100, seed=11
    )
    assert comp["f1_gain"] >= comp["required_margin"]
    assert comp["paired_f1"]["lower_bound"] > 0.0
    assert comp["fp_per_hour_not_worse"] is False
    assert comp["meets_rule"] is False


def test_comparison_fp_gate_accepts_equal_or_lower_keyword_free_fp():
    for base_fp, new_fp in ((0, 0), (1, 1), (2, 0)):
        base_rows, new_rows = _gate_rows(20, 0, 14, base_fp, new_fp)
        base = re_mod.summarize_rows(base_rows, n_boot=100, seed=13)
        new = re_mod.summarize_rows(new_rows, n_boot=100, seed=13)
        assert new["fp_per_hour"] <= base["fp_per_hour"]
        comp = re_mod.compute_comparison(
            base, new, baseline_rows=base_rows, new_rows=new_rows,
            n_boot=100, seed=13,
        )
        assert comp["fp_per_hour_not_worse"] is True
        assert comp["f1_gain"] >= comp["required_margin"]
        assert comp["paired_f1"]["lower_bound"] > 0.0
        assert comp["meets_rule"] is True


def test_comparison_ci_lower_bound_gate_rejects_nonpositive_ci():
    base_rows, new_rows = _gate_rows(20, 0, 14, 0, 0)
    base = re_mod.summarize_rows(base_rows, n_boot=100, seed=17)
    new = re_mod.summarize_rows(new_rows, n_boot=100, seed=17)
    comp = re_mod.compute_comparison(
        base, new, baseline_rows=base_rows, new_rows=base_rows,
        n_boot=100, seed=17,
    )
    assert comp["f1_gain"] >= comp["required_margin"]
    assert comp["fp_per_hour_not_worse"] is True
    assert comp["paired_f1"]["lower_bound"] <= 0.0
    assert comp["meets_rule"] is False


def test_comparison_gain_margin_gate_rejects_below_noise_margin():
    base_rows, new_rows = _gate_rows(20, 0, 14, 0, 0)
    base = re_mod.summarize_rows(base_rows, n_boot=100, seed=19)
    new = re_mod.summarize_rows(new_rows, n_boot=100, seed=19)
    below_margin = dict(new)
    below_margin["f1"] = round(float(base["f1"]) + 0.01, 6)
    comp = re_mod.compute_comparison(
        base, below_margin, baseline_rows=base_rows, new_rows=new_rows,
        n_boot=100, seed=19,
    )
    assert 0.0 < comp["f1_gain"] < comp["required_margin"]
    assert comp["fp_per_hour_not_worse"] is True
    assert comp["paired_f1"]["lower_bound"] > 0.0
    assert comp["meets_rule"] is False


def test_vendored_lkg_matcher_sha_and_baseline_scoring_uses_real_lkg_classes():
    lkg_path = MISSION_F_DIR / "lkg_matcher.py"
    raw = lkg_path.read_bytes()
    marker = b"# --- VERBATIM LKG MATCHER BELOW ---\n"
    assert marker in raw
    header, body = raw.split(marker, 1)
    assert hashlib.sha256(body).hexdigest() == re_mod.LKG_MATCHER_SOURCE_SHA256
    assert re_mod.LKG_MATCHER_SOURCE_SHA256.encode() in header
    assert hashlib.sha256(raw).hexdigest() == re_mod.LKG_MATCHER_SHA256
    assert re_mod.LKGKeywordMatcher is not re_mod.KeywordMatcher
    assert re_mod.LKGKeywordMatcher.__module__ == "mission_f_lkg_matcher"
    sample = {"id": "clip", "keywords": ["cô gái"], "duration_s": 10.0}
    transcripts = {"clip": {"baseline": "công gái", "hotwords": "công gái"}}
    baseline_rows = re_mod.score_rows([sample], transcripts, "lkg")
    new_rows = re_mod.score_rows([sample], transcripts, "new")
    assert baseline_rows[0]["detected"] == ["cô gái"]
    assert new_rows[0]["detected"] == []


def test_decode_kwargs_new_injects_stripped_hotwords_and_initial_prompt():
    kwargs = re_mod._decode_kwargs(
        "new",
        "  Cao Minh, Thảo Vy  ",
        "  Các từ khóa cần chú ý: Cao Minh.  ",
        "baseline",
    )
    assert kwargs["hotwords"] == "Cao Minh, Thảo Vy"
    assert kwargs["initial_prompt"] == "Các từ khóa cần chú ý: Cao Minh."
    assert kwargs["language"] == "vi"
    assert kwargs["vad_filter"] is True
    assert kwargs["beam_size"] == 5
    assert kwargs["temperature"] == 0.0
    assert kwargs["condition_on_previous_text"] is False
    assert kwargs["no_repeat_ngram_size"] == 3


def test_decode_kwargs_lkg_omits_hotwords_and_initial_prompt_even_when_set():
    for mode in ("baseline", None):
        if mode is None:
            kwargs = re_mod._decode_kwargs("lkg", "Cao Minh", "prompt")
        else:
            kwargs = re_mod._decode_kwargs("lkg", "Cao Minh", "prompt", mode)
        assert "hotwords" not in kwargs
        assert "initial_prompt" not in kwargs
        assert kwargs["beam_size"] == 5 and kwargs["language"] == "vi"


def test_decode_kwargs_omits_empty_and_whitespace_only_values():
    for hotwords, prompt, expect_hot, expect_prompt in (
        ("", "prompt", False, True),
        ("   \t\n", "prompt", False, True),
        ("Cao Minh", "", True, False),
        ("Cao Minh", "  \n", True, False),
        ("", "", False, False),
        ("  ", "  ", False, False),
    ):
        kwargs = re_mod._decode_kwargs("new", hotwords, prompt, "baseline")
        assert ("hotwords" in kwargs) is expect_hot, (hotwords, prompt, kwargs)
        assert ("initial_prompt" in kwargs) is expect_prompt, (hotwords, prompt, kwargs)
    # The same omission rule applies to the historical explicit hotwords mode.
    kwargs = re_mod._decode_kwargs("lkg", "  ", "  ", "hotwords")
    assert "hotwords" not in kwargs and "initial_prompt" not in kwargs


def test_transcribe_sample_real_backend_passes_kwargs_to_model(monkeypatch):
    import types

    recorded: list[dict[str, object]] = []

    class _StubModel:
        def transcribe(self, samples, **kwargs):
            recorded.append(dict(kwargs))
            return [], None

    fake_faster_whisper = types.ModuleType("faster_whisper")
    fake_faster_whisper.WhisperModel = lambda path, **kwargs: _StubModel()
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_faster_whisper)

    new_backend = re_mod.MissionFASRBackend(
        model_path="/nonexistent/local-ct2",
        model_name="small",
        version="new",
        hotwords="  Cao Minh, Thảo Vy  ",
        initial_prompt="  Các từ khóa cần chú ý: Cao Minh.  ",
    )
    text, elapsed = new_backend.transcribe_sample({"id": "clip-new"}, [0.0], "baseline")
    assert text == "" and elapsed >= 0.0
    assert recorded[-1]["hotwords"] == "Cao Minh, Thảo Vy"
    assert recorded[-1]["initial_prompt"] == "Các từ khóa cần chú ý: Cao Minh."
    assert recorded[-1]["beam_size"] == 5 and recorded[-1]["vad_filter"] is True

    lkg_backend = re_mod.MissionFASRBackend(
        model_path="/nonexistent/local-ct2",
        model_name="tiny",
        version="lkg",
        hotwords="Cao Minh, Thảo Vy",
        initial_prompt="Các từ khóa cần chú ý: Cao Minh.",
    )
    for mode, sample_id in (("baseline", "clip-lkg-baseline"),):
        lkg_backend.transcribe_sample({"id": sample_id}, [0.0], mode)
        assert "hotwords" not in recorded[-1]
        assert "initial_prompt" not in recorded[-1]
        assert recorded[-1]["beam_size"] == 5
    lkg_backend.transcribe_sample({"id": "clip-lkg-default"}, [0.0])
    assert "hotwords" not in recorded[-1]
    assert "initial_prompt" not in recorded[-1]


def test_main_wires_new_hotwords_prompt_toggles_and_lkg_never_sets_them(monkeypatch, tmp_path):
    dataset = _make_mini_dataset(tmp_path)
    scratch = tmp_path / "scratch"
    captured: list[dict[str, object]] = []

    def fake_backend(*args, **kwargs):
        captured.append(dict(kwargs))

        class _Backend:
            model_label = f"STUB {kwargs.get('version')} {kwargs.get('model_name', 'tiny')}"
            model_path = str(kwargs.get("model_path") or "/stub")
            hotwords = str(kwargs.get("hotwords", ""))
            initial_prompt = str(kwargs.get("initial_prompt", ""))

            def transcribe_sample(self, sample, samples, mode="baseline"):
                return "", 0.0

        return _Backend()

    monkeypatch.setattr(re_mod, "MissionFASRBackend", fake_backend)
    expected_hotwords = ", ".join(re_mod.TARGETS)
    expected_prompt = "Các từ khóa cần chú ý: " + ", ".join(re_mod.TARGETS) + "."
    base_argv = [
        "--split", "dev",
        "--dataset", str(dataset),
        "--scratch", str(scratch),
        "--runs", "1",
        "--bootstrap", "10",
        "--split-manifest", str(MISSION_F_DIR / "split_manifest.json"),
    ]

    def run_case(tag: str, extra: list[str]) -> dict[str, object]:
        out = tmp_path / f"out_{tag}.json"
        assert re_mod.main(base_argv + extra + ["--out", str(out)]) == 0
        assert captured, tag
        return captured[-1]

    default_new = run_case("new_default", ["--version", "new"])
    assert default_new["version"] == "new"
    assert default_new["model_name"] == "small"
    assert default_new["hotwords"] == expected_hotwords
    assert default_new["initial_prompt"] == expected_prompt

    no_hot = run_case("new_no_hot", ["--version", "new", "--no-new-hotwords"])
    assert no_hot["hotwords"] == ""
    assert no_hot["initial_prompt"] == expected_prompt

    explicit_hot_no_prompt = run_case(
        "new_hot_no_prompt",
        ["--version", "new", "--new-hotwords", "--no-new-initial-prompt"],
    )
    assert explicit_hot_no_prompt["hotwords"] == expected_hotwords
    assert explicit_hot_no_prompt["initial_prompt"] == ""

    lkg = run_case("lkg", ["--version", "lkg"])
    assert lkg["version"] == "lkg"
    assert not lkg.get("hotwords")
    assert not lkg.get("initial_prompt")


def test_merge_output_raises_loudly_on_corrupt_json(tmp_path):
    out = tmp_path / "corrupt.json"
    out.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt Mission F results JSON"):
        re_mod._merge_output(out, "lkg", {"leakage_check": {"passed": True}}, ["dev"])
    out.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected top-level object"):
        re_mod._merge_output(out, "lkg", {"leakage_check": {"passed": True}}, ["dev"])


def _write_tiny_wav(path: Path, seconds: float = 0.2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rate = 16000
    frames = int(rate * seconds)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * frames)


def _make_mini_dataset(root: Path) -> Path:
    dataset = root / "mission_f_dataset"
    for split_name, speaker, utterance in (
        ("dev", "VIVOSDEV01", "VIVOSDEV01_R002"),
        ("heldout", "VIVOSDEV02", "VIVOSDEV02_R005"),
    ):
        wav = dataset / "audio" / f"{split_name}_pos.wav"
        _write_tiny_wav(wav)
        samples = [{
            "id": f"{split_name}_pos",
            "split": split_name,
            "keywords": ["Cao Minh"],
            "targets": ["Cao Minh"],
            "target": "Cao Minh",
            "text": "Cao Minh vừa gọi điện.",
            "reference": "Cao Minh vừa gọi điện.",
            "snr_db": 10.0,
            "noise": "babble",
            "overlap": False,
            "sir_db": None,
            "duration_s": 0.2,
            "audio_path": str(wav),
            "wav": str(wav),
            "sha256": f"sha-{split_name}",
            "source": "vivos",
            "source_type": "vivos",
            "source_id": utterance,
            "utterance_id": utterance,
            "speaker": speaker,
            "tts_engine": None,
            "noise_seed": 100001 if split_name == "dev" else 200001,
            "real_speech": True,
            "tts_fallback": False,
            "negative_type": "",
        }]
        manifest = {
            "meta": {
                "split": split_name,
                "counts": {
                    "total_clips": 1,
                    "positive_clips": 1,
                    "negative_clips": 0,
                    "positive_targets": 1,
                    "negative_hours": 0.0,
                },
            },
            "samples": samples,
        }
        (dataset / f"{split_name}_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8"
        )
    return dataset


def test_harness_schema_cli_determinism_and_no_leakage(tmp_path):
    dataset = _make_mini_dataset(tmp_path)
    scratch = tmp_path / "scratch"
    out_one = tmp_path / "out_one.json"
    out_two = tmp_path / "out_two.json"
    argv_base = [
        "--version", "lkg", "--split", "both", "--dataset", str(dataset),
        "--scratch", str(scratch), "--runs", "3", "--bootstrap", "20",
        "--split-manifest", str(MISSION_F_DIR / "split_manifest.json"),
    ]
    assert re_mod.main(argv_base + ["--out", str(out_one), "--mock-asr"]) == 0
    assert re_mod.main(argv_base + ["--out", str(out_two), "--mock-asr"]) == 0
    payload_one = json.loads(out_one.read_text(encoding="utf-8"))
    payload_two = json.loads(out_two.read_text(encoding="utf-8"))
    assert {"baseline", "meta"}.issubset(payload_one)
    for split_name in ("dev", "heldout"):
        block = payload_one["baseline"][split_name]
        for key in (
            "precision", "recall", "f1", "tp", "fp", "fn", "expected_total",
            "per_class", "bootstrap", "repeated_run_variance", "fp_per_hour",
            "keyword_free_hours", "runs",
        ):
            assert key in block, (split_name, key)
        assert block["runs"] == 3
        assert len(block["run_metrics"]) == 3
        assert "recall_ci95" in block["bootstrap"]
        assert "f1_ci95" in block["bootstrap"]
        assert "keyword_free_fp_per_hour_ci95" in block["bootstrap"]
        assert set(block["per_class"]) == set(re_mod.TARGETS)
    assert payload_one["leakage_check"]["passed"] is True
    for split_name in ("dev", "heldout"):
        for key in ("precision", "recall", "f1", "tp", "fp", "fn", "expected_total", "fp_per_hour", "per_class"):
            assert payload_one["baseline"][split_name][key] == payload_two["baseline"][split_name][key]
    # The new-version output lives under the contract key "final" and gets a
    # paired comparison block once baseline and final are both present.
    assert re_mod.main(argv_base + [
        "--version", "new", "--out", str(out_one), "--mock-asr",
    ]) == 0
    merged = json.loads(out_one.read_text(encoding="utf-8"))
    assert {"baseline", "final", "meta", "comparison"}.issubset(merged)
    assert merged["meta"]["lkg_matcher_sha256"] == re_mod.LKG_MATCHER_SHA256
    assert merged["meta"]["lkg_matcher_source_sha256"] == re_mod.LKG_MATCHER_SOURCE_SHA256
    for split_name in ("dev", "heldout"):
        assert merged["final"][split_name]["runs"] == 3
        assert "paired_f1" in merged["comparison"][split_name]
        assert merged["comparison"][split_name]["paired_f1"]["clips_paired"] == 1
        assert merged["comparison"][split_name]["paired_recall"]["gain_ci95"] is not None


def test_evaluate_version_reports_cold_then_cached_and_detects(tmp_path):
    dataset = _make_mini_dataset(tmp_path)
    scratch = tmp_path / "scratch"

    class FakeBackend:
        model_label = "FAKE (totally synthetic test backend)"
        model_path = "/tmp/fake"
        hotwords = "Cao Minh, Thảo Vy, cô gái"
        initial_prompt = ""

        def transcribe_sample(self, sample, samples, mode="baseline"):
            if mode == "hotwords":
                return "Cao Minh vừa gọi điện", 0.01
            return "", 0.01

    payload = re_mod.evaluate_version(
        version="new",
        dataset_dir=dataset,
        split_names=("dev", "heldout"),
        backend=FakeBackend(),
        runs=3,
        bootstrap=20,
        scratch=scratch,
        split_manifest_path=MISSION_F_DIR / "split_manifest.json",
    )
    for split_name in ("dev", "heldout"):
        block = payload[split_name]
        assert block["tp"] == 1 and block["fp"] == 0 and block["recall"] == 1.0
        assert block["transcribe"]["first_run_was_cold"] is True
        assert block["transcribe"]["cold_decodes_first_run"] == 1
        assert block["repeated_run_variance"]["f1"] == 0.0
    payload_cached = re_mod.evaluate_version(
        version="new",
        dataset_dir=dataset,
        split_names=("dev",),
        backend=FakeBackend(),
        runs=1,
        bootstrap=20,
        scratch=scratch,
        split_manifest_path=MISSION_F_DIR / "split_manifest.json",
    )
    assert payload_cached["dev"]["transcribe"]["first_run_was_cold"] is False
    assert payload_cached["dev"]["transcribe"]["cache_hits_first_run"] == 1


def test_dataset_leakage_check_rejects_shared_identity_fields_and_carrier(tmp_path):
    base_dataset = _make_mini_dataset(tmp_path / "base")
    base = re_mod._dataset_leakage_check(base_dataset, MISSION_F_DIR / "split_manifest.json")
    assert base["passed"] is True
    assert base["records_checked"] == 2

    mutations = [
        ("speaker", "VIVOSDEV01"),
        ("utterance_id", "VIVOSDEV01_R002"),
        ("noise_seed", 100001),
        ("tts_engine", ["piper", 1.0]),
        ("carrier", "Cao Minh vừa gọi điện."),
    ]
    for field, value in mutations:
        dataset = _make_mini_dataset(tmp_path / f"leak_{field}")
        for split_name in ("dev", "heldout"):
            manifest_path = dataset / f"{split_name}_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["samples"][0][field] = value
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True),
                encoding="utf-8",
            )
        with pytest.raises(ValueError, match="leakage"):
            re_mod._dataset_leakage_check(dataset, MISSION_F_DIR / "split_manifest.json")


def test_dataset_leakage_check_rejects_shared_carrier_template_and_noise_range(tmp_path):
    dataset = _make_mini_dataset(tmp_path)
    committed = json.loads((MISSION_F_DIR / "split_manifest.json").read_text(encoding="utf-8"))

    shared_carrier = dict(committed)
    shared_carrier["carrier_templates_heldout"] = dict(committed["carrier_templates_heldout"])
    shared_carrier["carrier_templates_heldout"]["Cao Minh"] = [
        committed["carrier_templates_dev"]["Cao Minh"][0]
    ]
    bad_carrier = tmp_path / "bad_carrier_split.json"
    bad_carrier.write_text(json.dumps(shared_carrier, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="carrier_template"):
        re_mod._dataset_leakage_check(dataset, bad_carrier)

    overlapping = dict(committed)
    overlapping["noise_seed_ranges"] = {"dev": [100000, 250000], "heldout": [200000, 299999]}
    bad_range = tmp_path / "bad_range_split.json"
    bad_range.write_text(json.dumps(overlapping, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="noise_seed_range"):
        re_mod._dataset_leakage_check(dataset, bad_range)


def test_frozen_hashes_cover_mission_e_and_audio_whisper_without_git():
    spec = importlib.util.spec_from_file_location(
        "mission_f_check_frozen_test", MISSION_F_DIR / "check_frozen.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    result = module.check(ROOT, MISSION_F_DIR / "frozen_hashes.json")
    assert result["passed"] is True, result
    assert result["base_lkg"] == "dc3de0e02be6017c68be194beb7f130cfcf2390b"
    assert result["files_checked"] >= 35
    manifest = json.loads((MISSION_F_DIR / "frozen_hashes.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    for required in (
        "audio_whisper/two_streams.py",
        "audio_whisper/feature_flags.py",
        "audio_whisper/multihyp.py",
        "audio_whisper/cascade.py",
        "audio_whisper/feedback.py",
        "audio_whisper/matcher.py",
        "eval/mission_e/run_eval.py",
    ):
        assert required in files
        assert files[required] == module._sha256(ROOT / required)


def test_check_frozen_detects_modified_missing_and_extra(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "mission_f_check_frozen_mut_test", MISSION_F_DIR / "check_frozen.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    root = tmp_path / "root"
    (root / "audio_whisper").mkdir(parents=True)
    (root / "eval" / "mission_e").mkdir(parents=True)
    (root / "audio_whisper" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (root / "eval" / "mission_e" / "b.py").write_text("y = 2\n", encoding="utf-8")
    manifest = tmp_path / "frozen.json"
    good = {
        "base_lkg": "dc3de0e02be6017c68be194beb7f130cfcf2390b",
        "files": {
            "audio_whisper/a.py": module._sha256(root / "audio_whisper" / "a.py"),
            "eval/mission_e/b.py": module._sha256(root / "eval" / "mission_e" / "b.py"),
        },
    }
    manifest.write_text(json.dumps(good), encoding="utf-8")
    assert module.check(root, manifest)["passed"] is True
    (root / "audio_whisper" / "a.py").write_text("x = 2\n", encoding="utf-8")
    (root / "eval" / "mission_e" / "b.py").unlink()
    (root / "audio_whisper" / "extra.py").write_text("z = 3\n", encoding="utf-8")
    bad = module.check(root, manifest)
    assert bad["passed"] is False
    assert bad["modified"] == ["audio_whisper/a.py"]
    assert bad["missing"] == ["eval/mission_e/b.py"]
    assert bad["extra"] == ["audio_whisper/extra.py"]


def test_bootstrap_env_script_contract():
    script = MISSION_F_DIR / "bootstrap_env.sh"
    assert script.is_file()
    text = script.read_text(encoding="utf-8")
    assert "mf_venv" in text and "AGENTOS_SCRATCH" in text
    assert "faster-whisper" in text and "rapidfuzz" in text and "pytest" in text


def test_build_dataset_module_imports_mission_e_helpers_without_edit():
    spec = importlib.util.spec_from_file_location(
        "mission_f_build_dataset_test", MISSION_F_DIR / "build_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    assert module.TARGETS == ("Cao Minh", "Thảo Vy", "cô gái")
    assert tuple(module.SNRS) == (10.0, 5.0, 0.0, -5.0)
    assert module.NOISES == ("babble", "keyboard", "room")
    assert module.CODEC_BITRATE == "16k"
    assert module.PACKET_LOSS == 0.03
    assert hasattr(module.meg, "ffmpeg_codec")
    assert hasattr(module.meg, "synth_rir")
