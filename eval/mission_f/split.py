"""Mission F deterministic, speaker/recording-disjoint dev/held-out split.

The split is fixed and committed in ``split_manifest.json`` BEFORE any tuning.
Design:

* Real speech (VIVOS) is split by speaker id using a stable SHA-256 ordering
  (fixed seed).  No VIVOS speaker appears in both dev and held-out, therefore no
  utterance id can cross splits either.
* TTS voices/speeds (Mission E engine specs: piper length scales + espeak-ng
  voice/speed pairs) are split by stable hash; a TTS voice/speed belongs to one
  split only.
* Carrier sentence templates are split by stable hash per target so the exact
  spoken text+voice+recording triple never crosses splits.
* Noise seeds are drawn from disjoint numeric ranges: dev 100000..199999,
  held-out 200000..299999.  Every generated clip records its noise seed.
* ``check_no_leakage(manifest)`` raises ``ValueError`` on any shared speaker,
  utterance id, TTS engine, carrier template, noise seed or noise-seed range
  overlap, and also audits an optional per-clip ``records`` list.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

DEFAULT_SEED = 20261219
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "split_manifest.json"

# Cached VIVOS speakers in the guest read-only corpus (6 train + 2 test).
KNOWN_SPEAKERS = (
    "VIVOSSPK01",
    "VIVOSSPK02",
    "VIVOSSPK03",
    "VIVOSSPK04",
    "VIVOSSPK07",
    "VIVOSSPK08",
    "VIVOSDEV01",
    "VIVOSDEV02",
)

TTS_ENGINES = (
    ("piper", 0.9),
    ("piper", 1.0),
    ("piper", 1.2),
    ("espeak", ("vi", 130)),
    ("espeak", ("vi", 155)),
    ("espeak", ("vi", 175)),
    ("espeak", ("vi-vn-x-central", 130)),
    ("espeak", ("vi-vn-x-central", 155)),
    ("espeak", ("vi-vn-x-south", 155)),
)

TARGETS = ("Cao Minh", "Thảo Vy", "cô gái")

CARRIER_TEMPLATES: dict[str, tuple[str, ...]] = {
    "Cao Minh": (
        "{name} vừa gọi điện cho tôi lúc trưa.",
        "Anh {name} sẽ đến phòng họp lúc bảy giờ.",
        "Có ai thấy {name} ở tầng hai không?",
        "Để tôi nhắc {name} gọi lại sau.",
        "Sáng nay {name} mang tài liệu đến rồi.",
        "Phòng kỹ thuật đã gửi báo cáo cho {name}.",
        "Tối qua {name} trực ca đến mười giờ.",
        "Mọi người đang chờ {name} vào cuộc họp.",
    ),
    "Thảo Vy": (
        "{name} vừa gọi điện cho tôi lúc trưa.",
        "Anh {name} sẽ đến phòng họp lúc bảy giờ.",
        "Có ai thấy {name} ở tầng hai không?",
        "Để tôi nhắc {name} gọi lại sau.",
        "Sáng nay {name} mang tài liệu đến rồi.",
        "Phòng kỹ thuật đã gửi báo cáo cho {name}.",
        "Tối qua {name} trực ca đến mười giờ.",
        "Mọi người đang chờ {name} vào cuộc họp.",
    ),
    "cô gái": (
        "Cô gái đứng cạnh cửa sổ từ sáng.",
        "Hôm qua một cô gái hỏi đường vào trung tâm.",
        "Cô gái mang theo một chiếc balo xanh.",
        "Cô gái ngồi cạnh bàn đọc sách rất chăm chú.",
        "Ngoài sân có một cô gái đang chờ xe.",
        "Cô gái kể lại câu chuyện cho cả nhóm nghe.",
        "Buổi chiều cô gái ghé qua văn phòng lấy hồ sơ.",
        "Cô gái bật cười khi nghe tin vui đó.",
    ),
}

NOISE_SEED_RANGES = {
    "dev": [100000, 199999],
    "heldout": [200000, 299999],
}


def stable_digest(*parts: object) -> str:
    payload = "|".join(str(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _serialize_engine(engine: Sequence[object]) -> str:
    return json.dumps(engine, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def split_by_hash(
    items: Iterable[object],
    *,
    seed: int,
    salt: str,
    dev_fraction: float = 0.5,
) -> dict[str, list]:
    """Deterministically split unique items by SHA-256(seed|salt|item) order.

    The hash order is fixed for a given seed; the first ``round(n*dev_fraction)``
    items go to dev, the remainder to held-out.  Both splits are non-empty for
    ``len(items) >= 2``.
    """
    def key_of(item: object) -> str:
        return _serialize_engine(item) if isinstance(item, (list, tuple)) else str(item)

    keyed: dict[str, object] = {}
    for item in items:
        keyed.setdefault(key_of(item), item)
    unique = list(keyed.values())
    if len(unique) < 2:
        raise ValueError("need at least two items for a non-empty split")
    ordered = sorted(unique, key=lambda item: stable_digest(seed, salt, key_of(item)))
    cut = int(round(len(ordered) * float(dev_fraction)))
    cut = max(1, min(len(ordered) - 1, cut))
    return {"dev": ordered[:cut], "heldout": ordered[cut:]}


def assign_noise_seeds(split: str, index: int, *, salt: int = 0) -> int:
    """Deterministic noise seed from the split's exclusive numeric range."""
    if split not in NOISE_SEED_RANGES:
        raise ValueError(f"unknown split {split!r}")
    low, high = NOISE_SEED_RANGES[split]
    span = high - low + 1
    value = int.from_bytes(
        hashlib.sha256(f"noise|{split}|{salt}|{index}".encode("utf-8")).digest()[:8],
        "big",
    )
    return low + (value % span)


def discover_vivos_speakers(vivos_dir: str | Path | None) -> list[str]:
    """Speakers actually present as cached wave directories; [] when absent."""
    if not vivos_dir:
        return []
    root = Path(vivos_dir)
    speakers: set[str] = set()
    for split in ("train", "test"):
        waves = root / split / "waves"
        if not waves.is_dir():
            continue
        for child in waves.iterdir():
            if child.is_dir():
                speakers.add(child.name)
    return sorted(speakers)


def build_manifest(
    *,
    seed: int = DEFAULT_SEED,
    vivos_dir: str | Path | None = None,
    speakers: Sequence[str] | None = None,
    tts_engines: Sequence[Sequence[object]] | None = None,
) -> dict[str, object]:
    """Build the deterministic split manifest (also checked into the repo)."""
    vivos_speakers = discover_vivos_speakers(vivos_dir)
    if speakers is None:
        speakers = vivos_speakers or list(KNOWN_SPEAKERS)
    speaker_split = split_by_hash(speakers, seed=seed, salt="vivos-speaker")
    engines = list(tts_engines) if tts_engines is not None else [list(e) for e in TTS_ENGINES]
    engine_split = split_by_hash(engines, seed=seed, salt="tts-engine")

    carriers_dev: dict[str, list[str]] = {}
    carriers_heldout: dict[str, list[str]] = {}
    for target, templates in CARRIER_TEMPLATES.items():
        split = split_by_hash(templates, seed=seed, salt=f"carrier|{target}")
        carriers_dev[target] = [t.replace("{name}", target) for t in split["dev"]]
        carriers_heldout[target] = [t.replace("{name}", target) for t in split["heldout"]]

    speakers_dev = sorted(speaker_split["dev"])
    speakers_heldout = sorted(speaker_split["heldout"])
    engines_dev = [list(e) for e in engine_split["dev"]]
    engines_heldout = [list(e) for e in engine_split["heldout"]]

    utterance_ids: dict[str, list[str]] = {"dev": [], "heldout": []}
    if vivos_dir:
        root = Path(vivos_dir)
        dev_set, held_set = set(speakers_dev), set(speakers_heldout)
        seen: set[str] = set()
        for source_split in ("train", "test"):
            waves = root / source_split / "waves"
            if not waves.is_dir():
                continue
            for spk_dir in sorted(waves.iterdir()):
                if not spk_dir.is_dir():
                    continue
                bucket = "dev" if spk_dir.name in dev_set else ("heldout" if spk_dir.name in held_set else None)
                if bucket is None:
                    continue
                for wav in sorted(spk_dir.glob("*.wav")):
                    if wav.stem not in seen:
                        seen.add(wav.stem)
                        utterance_ids[bucket].append(wav.stem)
        utterance_ids["dev"].sort()
        utterance_ids["heldout"].sort()
        shared_ids = set(utterance_ids["dev"]) & set(utterance_ids["heldout"])
        if shared_ids:
            raise ValueError(f"VIVOS utterance id leakage: {sorted(shared_ids)[:5]}")
    utterance_stats = {
        split: {
            "count": len(ids),
            "sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest(),
        }
        for split, ids in utterance_ids.items()
    }

    manifest: dict[str, object] = {
        "version": 1,
        "mission": "mission_f",
        "seed": int(seed),
        "rule": (
            "SHA-256 stable hash ordering with committed seed; VIVOS split by "
            "speaker id; TTS engine specs and carrier templates split by hash; "
            "noise seeds from disjoint per-split numeric ranges"
        ),
        "speakers_dev": speakers_dev,
        "speakers_heldout": speakers_heldout,
        "tts_engines_dev": engines_dev,
        "tts_engines_heldout": engines_heldout,
        "carrier_templates_dev": carriers_dev,
        "carrier_templates_heldout": carriers_heldout,
        "noise_seed_ranges": {k: list(v) for k, v in NOISE_SEED_RANGES.items()},
        "utterance_id_rule": "VIVOS utterance ids are prefixed by speaker id; speaker-disjoint split makes them disjoint; full lists are materialized by build_dataset records",
        "utterance_ids_dev": [],
        "utterance_ids_heldout": [],
        "utterance_id_stats": utterance_stats,
        "vivos_speakers_observed": sorted(vivos_speakers),
        "counts": {
            "speakers_dev": len(speakers_dev),
            "speakers_heldout": len(speakers_heldout),
            "tts_engines_dev": len(engines_dev),
            "tts_engines_heldout": len(engines_heldout),
            "utterance_ids_dev": len(utterance_ids["dev"]),
            "utterance_ids_heldout": len(utterance_ids["heldout"]),
        },
    }
    check_no_leakage(manifest)
    return manifest


def _overlap(left: Iterable[object], right: Iterable[object]) -> list[str]:
    left_set = {_serialize_engine(x) if isinstance(x, (list, tuple)) else str(x) for x in left}
    right_set = {_serialize_engine(x) if isinstance(x, (list, tuple)) else str(x) for x in right}
    return sorted(left_set & right_set)


def check_no_leakage(manifest: Mapping[str, object]) -> None:
    """Raise ``ValueError`` if dev and held-out share any identity/recording unit."""
    problems: list[str] = []
    pairs = (
        ("speaker", "speakers_dev", "speakers_heldout"),
        ("utterance_id", "utterance_ids_dev", "utterance_ids_heldout"),
        ("tts_engine", "tts_engines_dev", "tts_engines_heldout"),
        ("noise_seed", "noise_seeds_dev", "noise_seeds_heldout"),
    )
    for label, dev_key, held_key in pairs:
        shared = _overlap(manifest.get(dev_key) or [], manifest.get(held_key) or [])
        if shared:
            problems.append(f"shared {label}: {shared[:5]}")

    dev_carriers = [
        text
        for values in (manifest.get("carrier_templates_dev") or {}).values()
        for text in (values or [])
    ]
    held_carriers = [
        text
        for values in (manifest.get("carrier_templates_heldout") or {}).values()
        for text in (values or [])
    ]
    shared_carriers = _overlap(dev_carriers, held_carriers)
    if shared_carriers:
        problems.append(f"shared carrier_template: {shared_carriers[:5]}")

    ranges = manifest.get("noise_seed_ranges") or {}
    if isinstance(ranges, Mapping) and "dev" in ranges and "heldout" in ranges:
        try:
            dlow, dhigh = int(ranges["dev"][0]), int(ranges["dev"][1])
            hlow, hhigh = int(ranges["heldout"][0]), int(ranges["heldout"][1])
            if not (dhigh < hlow or hhigh < dlow):
                problems.append(f"shared noise_seed_range: {ranges}")
        except Exception:
            problems.append("invalid noise_seed_ranges")
    elif ranges:
        problems.append("noise_seed_ranges missing dev/heldout")

    records = manifest.get("records")
    if isinstance(records, list) and records:
        seen: dict[str, dict[str, str]] = {
            "speaker": {},
            "utterance_id": {},
            "noise_seed": {},
            "tts_engine": {},
            "carrier": {},
        }
        for record in records:
            rec = record if isinstance(record, Mapping) else {}
            split = str(rec.get("split") or "")
            if split not in ("dev", "heldout"):
                continue
            fields = {
                "speaker": rec.get("speaker"),
                "utterance_id": rec.get("utterance_id") or rec.get("source_id"),
                "noise_seed": rec.get("noise_seed"),
                "tts_engine": rec.get("tts_engine"),
                "carrier": rec.get("carrier"),
            }
            for key, value in fields.items():
                if value in (None, ""):
                    continue
                text = _serialize_engine(value) if isinstance(value, (list, tuple)) else str(value)
                previous = seen[key].get(text)
                if previous is not None and previous != split:
                    problems.append(f"shared record {key}: {text}")
                else:
                    seen[key][text] = split

    if problems:
        raise ValueError("Mission F split leakage: " + "; ".join(problems))


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Write Mission F split manifest")
    parser.add_argument("--out", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--vivos-dir", default="/opt/mission_e_cache/vivos")
    args = parser.parse_args(argv)
    vivos = Path(args.vivos_dir)
    manifest = build_manifest(
        seed=args.seed,
        vivos_dir=vivos if vivos.is_dir() else None,
    )
    Path(args.out).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "out": args.out,
        "speakers_dev": manifest["speakers_dev"],
        "speakers_heldout": manifest["speakers_heldout"],
        "utterance_ids_dev": manifest["counts"]["utterance_ids_dev"],
        "utterance_ids_heldout": manifest["counts"]["utterance_ids_heldout"],
        "leakage_check": "ok",
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
