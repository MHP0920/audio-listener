"""Mission F split determinism and leakage-check tests (no model/audio writes)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MISSION_F_DIR = ROOT / "eval" / "mission_f"
if str(MISSION_F_DIR) not in sys.path:
    sys.path.insert(0, str(MISSION_F_DIR))

import split as mf_split  # noqa: E402


def test_split_by_hash_is_deterministic_and_balanced():
    speakers = [f"SPK{i:02d}" for i in range(8)]
    first = mf_split.split_by_hash(speakers, seed=123, salt="speaker")
    second = mf_split.split_by_hash(list(reversed(speakers)), seed=123, salt="speaker")
    assert first == second
    assert len(first["dev"]) == 4 and len(first["heldout"]) == 4
    assert set(first["dev"]).isdisjoint(first["heldout"])
    other = mf_split.split_by_hash(speakers, seed=124, salt="speaker")
    assert other == first or set(other["dev"]) != set(first["dev"]) or set(other["heldout"]) != set(first["heldout"])


def test_build_manifest_disjoint_and_no_leakage():
    manifest_a = mf_split.build_manifest(seed=mf_split.DEFAULT_SEED)
    manifest_b = mf_split.build_manifest(seed=mf_split.DEFAULT_SEED)
    assert manifest_a == manifest_b
    mf_split.check_no_leakage(manifest_a)
    assert set(manifest_a["speakers_dev"]).isdisjoint(manifest_a["speakers_heldout"])
    assert set(map(json.dumps, manifest_a["tts_engines_dev"])).isdisjoint(
        set(map(json.dumps, manifest_a["tts_engines_heldout"]))
    )
    dev_carriers = [t for v in manifest_a["carrier_templates_dev"].values() for t in v]
    held_carriers = [t for v in manifest_a["carrier_templates_heldout"].values() for t in v]
    assert set(dev_carriers).isdisjoint(held_carriers)
    assert set(manifest_a["noise_seed_ranges"]["dev"]).isdisjoint(
        manifest_a["noise_seed_ranges"]["heldout"]
    )


def test_committed_manifest_exists_and_passes_leakage_check():
    manifest = json.loads(mf_split.DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    mf_split.check_no_leakage(manifest)
    assert manifest["mission"] == "mission_f"
    assert manifest["seed"] == mf_split.DEFAULT_SEED
    assert set(manifest["speakers_dev"]).isdisjoint(manifest["speakers_heldout"])
    assert manifest["noise_seed_ranges"]["dev"][1] < manifest["noise_seed_ranges"]["heldout"][0]
    assert manifest["counts"]["speakers_dev"] == len(manifest["speakers_dev"])
    assert manifest["utterance_id_stats"]["dev"]["count"] > 0
    regenerated = mf_split.build_manifest(seed=manifest["seed"])
    assert regenerated["speakers_dev"] == manifest["speakers_dev"]
    assert regenerated["speakers_heldout"] == manifest["speakers_heldout"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("speakers_dev", "VIVOSSPK02"),
        ("utterance_ids_dev", "VIVOSSPK02_R001"),
        ("noise_seeds_dev", 200123),
        ("tts_engines_dev", ["espeak", ["vi", 130]]),
        ("carrier_templates_dev", ["Tối qua Cao Minh trực ca đến mười giờ."]),
    ],
)
def test_injected_shared_field_is_detected(field, value):
    manifest = copy.deepcopy(json.loads(mf_split.DEFAULT_MANIFEST.read_text(encoding="utf-8")))
    if field == "utterance_ids_dev":
        manifest["utterance_ids_dev"] = [value]
        manifest["utterance_ids_heldout"] = [value]
    elif field == "noise_seeds_dev":
        manifest["noise_seeds_dev"] = [value]
        manifest["noise_seeds_heldout"] = [value]
    elif field == "carrier_templates_dev":
        manifest["carrier_templates_dev"] = {"Cao Minh": [value]}
        manifest["carrier_templates_heldout"] = {"Cao Minh": [value]}
    elif field == "speakers_dev":
        manifest["speakers_dev"] = [value]
    elif field == "tts_engines_dev":
        manifest["tts_engines_dev"] = [value]
    with pytest.raises(ValueError, match="leakage"):
        mf_split.check_no_leakage(manifest)


def test_injected_shared_noise_range_and_records_detected():
    manifest = copy.deepcopy(json.loads(mf_split.DEFAULT_MANIFEST.read_text(encoding="utf-8")))
    manifest["noise_seed_ranges"] = {"dev": [100, 250], "heldout": [200, 350]}
    with pytest.raises(ValueError, match="noise_seed_range"):
        mf_split.check_no_leakage(manifest)

    manifest = copy.deepcopy(json.loads(mf_split.DEFAULT_MANIFEST.read_text(encoding="utf-8")))
    manifest["records"] = [
        {"split": "dev", "speaker": "VIVOSSPK01", "utterance_id": "VIVOSSPK01_R001", "noise_seed": 101, "tts_engine": ["piper", 1.0]},
        {"split": "heldout", "speaker": "VIVOSSPK02", "utterance_id": "VIVOSSPK01_R001", "noise_seed": 201, "tts_engine": ["piper", 0.9]},
    ]
    with pytest.raises(ValueError, match="shared record utterance_id"):
        mf_split.check_no_leakage(manifest)


def test_noise_seeds_are_deterministic_and_range_exclusive():
    dev = [mf_split.assign_noise_seeds("dev", i) for i in range(200)]
    dev_again = [mf_split.assign_noise_seeds("dev", i) for i in range(200)]
    held = [mf_split.assign_noise_seeds("heldout", i) for i in range(200)]
    assert dev == dev_again
    assert set(dev).isdisjoint(held)
    assert all(100000 <= x <= 199999 for x in dev)
    assert all(200000 <= x <= 299999 for x in held)
    with pytest.raises(ValueError):
        mf_split.assign_noise_seeds("unknown", 0)
