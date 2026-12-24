"""Model presets, licence table and the explicit in-app downloader (v5)."""
from __future__ import annotations
import os, shutil, subprocess, urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence
LICENCE_CHECK_DATE = "2026-12-11"
HF_BASE = "https://huggingface.co"
class PresetError(RuntimeError):
    pass
class DownloadCancelled(PresetError):
    pass
@dataclass(frozen=True)
class ModelCard:
    key: str
    display: str
    repo_id: str
    licence: str
    licence_url: str
    licence_clear: bool
    bundled: bool
    ct2_ready: bool
    approx_bytes: int = 0
    notes: str = ""
    aliases: tuple[str, ...] = ()
    convert: bool = False
    @property
    def requires_in_app_download(self) -> bool:
        return (not self.licence_clear) or self.convert or (not self.bundled)
    def as_row(self) -> dict[str, object]:
        return {"key": self.key, "display": self.display, "repo_id": self.repo_id,
                "licence": self.licence, "licence_url": self.licence_url,
                "licence_clear": self.licence_clear, "bundled": self.bundled,
                "ct2_ready": self.ct2_ready, "convert": self.convert,
                "approx_bytes": self.approx_bytes, "notes": self.notes,
                "requires_in_app_download": self.requires_in_app_download}
MODEL_CARDS: dict[str, ModelCard] = {
    "phowhisper-large-ct2": ModelCard("phowhisper-large-ct2", "PhoWhisper Large (CT2, Vietnamese)",
        "qbsmlabs/PhoWhisper-large", "BSD-3-Clause (upstream vinai/PhoWhisper-large); CT2 conversion",
        "https://huggingface.co/vinai/PhoWhisper-large", True, False, True, 3_100_000_000,
        "Default for the Zoom/noisy-speech preset on GPU.", ("phowhisper-large", "pho-large")),
    "phowhisper-medium-ct2": ModelCard("phowhisper-medium-ct2", "PhoWhisper Medium (CT2, Vietnamese)",
        "qbsmlabs/PhoWhisper-medium", "BSD-3-Clause (upstream vinai/PhoWhisper-medium); CT2 conversion",
        "https://huggingface.co/vinai/PhoWhisper-medium", True, False, True, 1_500_000_000,
        "CPU/medium-RAM Zoom option.", ("phowhisper-medium",)),
    "phowhisper-small-ct2": ModelCard("phowhisper-small-ct2", "PhoWhisper Small (CT2, Vietnamese)",
        "qbsmlabs/PhoWhisper-small", "BSD-3-Clause (upstream vinai/PhoWhisper-small); CT2 conversion",
        "https://huggingface.co/vinai/PhoWhisper-small", True, False, True, 1_000_000_000,
        "Low-RAM CPU Zoom option.", ("phowhisper-small",)),
    "vietlyrics-large-v2": ModelCard("vietlyrics-large-v2", "VietLyrics Large v2 (Vietnamese lyrics)",
        "xyzDivergence/whisper-large-v2-vietnamese-lyrics-transcription",
        "Apache-2.0 (HF card kelvinbksoh/whisper-large-v2-vietnamese-lyrics-transcription)",
        "https://huggingface.co/kelvinbksoh/whisper-large-v2-vietnamese-lyrics-transcription",
        True, False, False, 3_100_000_000,
        "arXiv 2510.22295 WER 20.1% on music vs 38.3% PhoWhisper-large; convert with ct2-transformers-converter.",
        ("vietlyrics-large", "kelvinbksoh-large-v2"), True),
    "vietlyrics-medium": ModelCard("vietlyrics-medium", "VietLyrics Medium (Vietnamese lyrics)",
        "xyzDivergence/whisper-medium-vietnamese-lyrics-transcription",
        "Apache-2.0 (HF card kelvinbksoh/whisper-medium-vietnamese-lyrics-transcription)",
        "https://huggingface.co/kelvinbksoh/whisper-medium-vietnamese-lyrics-transcription",
        True, False, False, 1_500_000_000, "Smaller music model; conversion required.", ("vietlyrics-medium",), True),
    "vietlyrics-small": ModelCard("vietlyrics-small", "VietLyrics Small (Vietnamese lyrics)",
        "xyzDivergence/whisper-small-vietnamese-lyrics-transcription",
        "Apache-2.0 (HF card kelvinbksoh/whisper-small-vietnamese-lyrics-transcription)",
        "https://huggingface.co/kelvinbksoh/whisper-small-vietnamese-lyrics-transcription",
        True, False, False, 500_000_000, "Low-RAM music model; conversion required.", ("vietlyrics-small",), True),
    "whisper-original-turbo": ModelCard("whisper-original-turbo", "Original Whisper Large v3 Turbo",
        "deepdml/faster-whisper-large-v3-turbo-ct2", "MIT",
        "https://huggingface.co/openai/whisper-large-v3-turbo", True, False, True,
        1_600_000_000, "Kept selectable as requested; not the noisy-speech default.", ("turbo", "large-v3-turbo")),
    "whisper-original-large-v3": ModelCard("whisper-original-large-v3", "Original Whisper Large v3",
        "Systran/faster-whisper-large-v3", "MIT", "https://huggingface.co/openai/whisper-large-v3",
        True, False, True, 3_100_000_000, "Original multilingual Whisper option.", ("large-v3", "large")),
}
LICENCE_TABLE = tuple(card.as_row() for card in MODEL_CARDS.values())
def licence_rows():
    return [card.as_row() for card in MODEL_CARDS.values()]
def card_for(key: str) -> ModelCard:
    if key in MODEL_CARDS:
        return MODEL_CARDS[key]
    needle = str(key).strip().casefold()
    for card in MODEL_CARDS.values():
        if needle == card.key.casefold() or needle in {alias.casefold() for alias in card.aliases}:
            return card
        if needle == card.repo_id.casefold():
            return card
    raise PresetError(f"Unknown preset model {key!r}")
@dataclass(frozen=True)
class Preset:
    name: str
    model_key: str
    vad_filter: bool
    no_speech_threshold: float
    chunk_seconds: int = 10
    description: str = ""
    note: str = ""
    model_keys: tuple[str, ...] = ()
    def as_dict(self):
        return {"name": self.name, "model_key": self.model_key,
                "vad_filter": self.vad_filter, "no_speech_threshold": self.no_speech_threshold,
                "chunk_seconds": self.chunk_seconds, "description": self.description,
                "note": self.note, "model_keys": list(self.model_keys)}
PRESET_ZOOM = "Giọng nói / Zoom"
PRESET_MUSIC = "Nhạc"
PRESET_ORIGINAL = "Whisper gốc"
PRESETS = {
    PRESET_ZOOM: Preset(PRESET_ZOOM, "phowhisper-large-ct2", True, 0.95, 10,
        "PhoWhisper (large on GPU, small/medium on CPU by RAM), VAD on.",
        "Noisy rooms/Zoom: PhoWhisper-large CT2 on GPU; small on <8 GB RAM CPU and medium on >=8 GB. VAD on. Provisional; not measured live on the user's GTX 1080 Ti.",
        ("phowhisper-large-ct2", "phowhisper-medium-ct2", "phowhisper-small-ct2")),
    PRESET_MUSIC: Preset(PRESET_MUSIC, "vietlyrics-large-v2", False, 0.60, 10,
        "VietLyrics Whisper (small/medium/large-v2) converted to CT2, VAD off.",
        "Music: VietLyrics small/medium/large-v2 converted to CT2, VAD off (VAD removed chorus segments 136-154 s etc. in the user's measurement). No vocal separation.",
        ("vietlyrics-small", "vietlyrics-medium", "vietlyrics-large-v2")),
    PRESET_ORIGINAL: Preset(PRESET_ORIGINAL, "whisper-original-turbo", True, 0.60, 10,
        "Original Whisper large-v3-turbo/other sizes (always selectable).",
        "Original Whisper remains available; known to hallucinate on songs.",
        ("whisper-original-turbo", "whisper-original-large-v3")),
}
PRESET_NAMES = tuple(PRESETS)
def get_preset(name: str):
    if name in PRESETS:
        return PRESETS[name]
    folded = str(name).strip().casefold()
    for preset in PRESETS.values():
        if folded == preset.name.casefold():
            return preset
    return None
def preset_gui_config(name: str):
    preset = get_preset(name)
    if preset is None:
        return None
    return {"vad_filter": preset.vad_filter, "no_speech_threshold": preset.no_speech_threshold,
            "chunk_seconds": preset.chunk_seconds, "note": preset.note,
            "model_key": preset.model_key, "model_keys": preset.model_keys,
            "description": preset.description}
def choose_model_for_preset(name: str, *, device: str = "cpu", ram_mb: int = 0):
    preset = get_preset(name)
    if preset is None:
        raise PresetError(f"Unknown preset {name!r}")
    if name in {PRESET_MUSIC, PRESET_ORIGINAL}:
        return card_for(preset.model_key)
    if str(device).lower().startswith("cuda"):
        return card_for("phowhisper-large-ct2")
    if ram_mb == 0 or ram_mb >= 8 * 1024:
        return card_for("phowhisper-medium-ct2")
    return card_for("phowhisper-small-ct2")
ProgressCallback = Callable[[int, int], None]
FetchCallback = Callable[[str, Path, ProgressCallback | None, object | None], None]
ConvertCallback = Callable[[str, Path, ProgressCallback | None, object | None], None]
DEFAULT_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.json", "preprocessor_config.json")
def _is_cancelled(cancel):
    if cancel is None: return False
    if callable(cancel) and not hasattr(cancel, "is_set"): return bool(cancel())
    try: return bool(cancel.is_set())
    except Exception: return False
def _emit(progress, done, total):
    if progress is not None: progress(max(0, int(done)), max(1, int(total)))
def _http_fetch(url, destination, progress, cancel):
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "audio-whisper/5"})
    with urllib.request.urlopen(request, timeout=60) as response:
        total = int(response.headers.get("Content-Length") or 0); done = 0
        _emit(progress, done, total or 1)
        with destination.open("wb") as handle:
            while True:
                if _is_cancelled(cancel): raise DownloadCancelled("download cancelled")
                block = response.read(1024 * 256)
                if not block: break
                handle.write(block); done += len(block); _emit(progress, done, total or done)
    _emit(progress, done, total or done)
def download_model(key: str, destination, *, files=None, fetch=None, progress=None, cancel=None, revision="main"):
    card = card_for(key); target = Path(destination).expanduser(); target.mkdir(parents=True, exist_ok=True)
    chosen_files = tuple(files or DEFAULT_FILES); fetch_impl = fetch or _http_fetch; total_files = len(chosen_files)
    for index, filename in enumerate(chosen_files):
        if _is_cancelled(cancel): raise DownloadCancelled("download cancelled")
        url = f"{HF_BASE}/{card.repo_id}/resolve/{revision}/{filename}"; path = target / filename
        def _one_progress(done, total, _index=index):
            base = _index / float(total_files); span = 1.0 / float(total_files)
            fraction = (done / float(total)) if total else 0.0
            _emit(progress, int((base + min(1.0, fraction) * span) * 1000), 1000)
        fetch_impl(url, path, _one_progress, cancel)
        if _is_cancelled(cancel): raise DownloadCancelled("download cancelled")
    return target
def convert_to_ct2(source, output, *, converter=None, progress=None, cancel=None, python=None):
    if _is_cancelled(cancel): raise DownloadCancelled("conversion cancelled")
    _emit(progress, 0, 1); target = Path(output).expanduser()
    if converter is not None:
        converter(str(source), target, progress, cancel)
    else:
        executable = shutil.which("ct2-transformers-converter")
        if executable is None:
            raise PresetError("ct2-transformers-converter is not installed. Install ctranslate2 and run the conversion from the in-app button.")
        try: subprocess.run([executable, "--model", str(source), "--output_dir", str(target)], check=True)
        except subprocess.CalledProcessError as exc: raise PresetError(f"ct2 conversion failed: {exc}") from exc
    if _is_cancelled(cancel): raise DownloadCancelled("conversion cancelled")
    _emit(progress, 1, 1); return target
def install_preset_model(key: str, destination, *, fetch=None, converter=None, progress=None, cancel=None, files=None):
    card = card_for(key); destination_path = Path(destination).expanduser(); source_dir = destination_path / ".source"
    download_model(key, source_dir, files=files, fetch=fetch, progress=progress, cancel=cancel)
    if not card.convert: return source_dir
    return convert_to_ct2(source_dir, destination_path, converter=converter, progress=progress, cancel=cancel)
def download_button_available() -> bool:
    return True
__all__ = ["DEFAULT_FILES", "DownloadCancelled", "LICENCE_CHECK_DATE", "LICENCE_TABLE", "MODEL_CARDS", "PRESETS", "PRESET_MUSIC", "PRESET_NAMES", "PRESET_ORIGINAL", "PRESET_ZOOM", "Preset", "PresetError", "card_for", "choose_model_for_preset", "convert_to_ct2", "download_button_available", "download_model", "get_preset", "install_preset_model", "licence_rows", "preset_gui_config"]
