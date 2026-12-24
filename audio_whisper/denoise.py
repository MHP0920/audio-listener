"""Optional speech denoiser, default OFF and lazily imported (v5)."""
from __future__ import annotations
import importlib, logging, sys
from typing import Protocol, runtime_checkable
import numpy as np
logger = logging.getLogger(__name__)
DENOISE_DEFAULT = False
@runtime_checkable
class Denoiser(Protocol):
    def denoise(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray: ...
class NullDenoiser:
    def denoise(self, samples, sample_rate=16000): return np.asarray(samples, dtype=np.float32).reshape(-1)
class DeepFilterNetDenoiser:
    def __init__(self, model_dir=None): self.model_dir = model_dir; self._df = None; self._state = None
    def _load(self):
        if self._df is not None: return self._df
        try: import df
        except Exception as exc:
            raise RuntimeError("DeepFilterNet is not installed. Install 'deepfilternet' or leave denoising OFF.") from exc
        self._df = df; return df
    def denoise(self, samples, sample_rate=16000):
        data = np.asarray(samples, dtype=np.float32).reshape(-1)
        if data.size == 0: return data
        df = self._load()
        try:
            import librosa
            resampled = librosa.resample(data, orig_sr=sample_rate, target_sr=48000)
            enhanced = df.enhance(resampled, sr=48000, model_dir=self.model_dir)
            return np.asarray(librosa.resample(enhanced, orig_sr=48000, target_sr=sample_rate), dtype=np.float32).reshape(-1)
        except Exception as exc:
            logger.warning("denoiser failed; returning original audio: %s", exc); return data
def load_denoiser(enabled=DENOISE_DEFAULT, *, backend="deepfilternet", model_dir=None, denoiser=None):
    if not enabled: return None
    if denoiser is not None: return denoiser
    if backend.casefold() in {"deepfilternet", "df"}: return DeepFilterNetDenoiser(model_dir=model_dir)
    if backend.casefold() in {"none", "off"}: return None
    raise ValueError(f"Unknown denoiser backend {backend!r}")
def apply_denoise(samples, *, enabled=DENOISE_DEFAULT, denoiser=None, sample_rate=16000):
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not enabled: return data
    if denoiser is None and not denoise_available(): return data
    active = denoiser or load_denoiser(True)
    if active is None: return data
    return np.asarray(active.denoise(data, sample_rate), dtype=np.float32).reshape(-1)
__all__ = [
    "DENOISE_DEFAULT", "DENOISE_INSTALL_HINT", "DeepFilterNetDenoiser", "Denoiser",
    "NullDenoiser", "apply_denoise", "denoise_available", "load_denoiser",
    "reset_availability_cache",
]
DENOISE_INSTALL_HINT = (
    "DeepFilterNet ('df') is not installed. Denoise is optional: install with "
    "'pip install deepfilternet' (pulls torch; not bundled in the app)."
)
_DF_AVAILABLE: bool | None = None
def reset_availability_cache() -> None:
    """Forget the cached probe result (used by tests/tools)."""
    global _DF_AVAILABLE
    _DF_AVAILABLE = None
def denoise_available(*, refresh: bool = False) -> bool:
    """Return True only when the optional ``df`` module can be imported."""
    global _DF_AVAILABLE
    if sys.modules.get("df", "missing-sentinel") is None:
        return False
    if _DF_AVAILABLE is None or refresh:
        try: importlib.import_module("df")
        except Exception: _DF_AVAILABLE = False
        else: _DF_AVAILABLE = True
    return bool(_DF_AVAILABLE)
