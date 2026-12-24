"""CPU-only text-independent acoustic keyword scoring (Mission E, item 4).

Implements a CB-Whisper-style open-vocabulary keyword-vs-filler acoustic score
using Whisper encoder embeddings when faster-whisper is installed.  The scorer
never reads a transcript: templates are acoustic embeddings built from clean
keyword audio, and filler templates subtract background/negative similarity.
Everything is CPU-only, lazy-imported and injectable for tests.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000


def _normalize(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if norm <= 1e-12:
        return array
    return array / norm


def _pool(embedding) -> np.ndarray:
    array = np.asarray(embedding, dtype=np.float32)
    if array.ndim == 0:
        return _normalize(array.reshape(1))
    if array.ndim == 1:
        return _normalize(array)
    return _normalize(array.mean(axis=0))


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(_normalize(left), _normalize(right)))


@dataclass
class AcousticKWSScore:
    keyword: str
    score: float
    raw_similarity: float
    filler_similarity: float
    best_template: int = -1

    def as_dict(self) -> dict[str, object]:
        return {
            "keyword": self.keyword,
            "score": round(float(self.score), 6),
            "raw_similarity": round(float(self.raw_similarity), 6),
            "filler_similarity": round(float(self.filler_similarity), 6),
            "best_template": int(self.best_template),
        }


@dataclass
class AcousticKWSMatch:
    keyword: str
    score: float
    raw_similarity: float
    filler_similarity: float
    best_template: int = -1

    @property
    def similarity(self) -> float:
        return self.score


class AcousticKWS:
    """Text-independent keyword-vs-filler scorer over acoustic embeddings."""

    def __init__(
        self,
        keywords: str | Iterable[str] | None = None,
        *,
        embedder: Callable | None = None,
        threshold: float = 0.05,
        templates: Mapping[str, Sequence] | None = None,
        filler_templates: Sequence | None = None,
    ) -> None:
        if isinstance(keywords, str):
            self.keywords = [item.strip() for item in keywords.replace(";", ",").split(",") if item.strip()]
        else:
            self.keywords = [str(item).strip() for item in (keywords or []) if str(item).strip()]
        self.embedder = embedder
        self.threshold = float(threshold)
        self.templates: dict[str, list[np.ndarray]] = {}
        self.filler_templates: list[np.ndarray] = []
        if templates:
            self.fit(templates, filler_templates)

    @property
    def available(self) -> bool:
        return self.embedder is not None

    def _embed(self, audio_or_embedding) -> np.ndarray:
        if isinstance(audio_or_embedding, np.ndarray) and audio_or_embedding.ndim >= 1:
            if self.embedder is not None:
                return _pool(self.embedder(audio_or_embedding))
            return _pool(audio_or_embedding)
        if self.embedder is None:
            raise RuntimeError("no acoustic embedder configured (CPU-only Whisper encoder unavailable)")
        return _pool(self.embedder(audio_or_embedding))

    def fit(
        self,
        templates: Mapping[str, Sequence],
        filler_templates: Sequence | None = None,
    ) -> "AcousticKWS":
        """Install keyword template embeddings (and optional filler templates)."""
        built: dict[str, list[np.ndarray]] = {}
        for keyword, values in templates.items():
            if isinstance(values, np.ndarray) and values.ndim in (1, 2):
                items = [values]
            elif isinstance(values, (str, bytes)) or hasattr(values, "read"):
                items = [values]
            else:
                items = list(values)
            built[str(keyword)] = [self._embed(item) for item in items if item is not None]
        self.templates = built
        self.filler_templates = [self._embed(item) for item in (filler_templates or []) if item is not None]
        if not self.keywords:
            self.keywords = list(built)
        return self

    def _score_embedding(self, embedding: np.ndarray) -> list[AcousticKWSScore]:
        vector = _pool(embedding)
        filler = max((_cosine(vector, template) for template in self.filler_templates), default=0.0)
        scores: list[AcousticKWSScore] = []
        for keyword in self.keywords:
            keyword_templates = self.templates.get(keyword, [])
            if not keyword_templates:
                scores.append(AcousticKWSScore(keyword, -1.0, 0.0, filler, -1))
                continue
            sims = [_cosine(vector, template) for template in keyword_templates]
            best_index = max(range(len(sims)), key=lambda index: sims[index])
            raw = float(sims[best_index])
            score = raw - filler if self.filler_templates else raw
            scores.append(
                AcousticKWSScore(
                    keyword=keyword,
                    score=round(score, 6),
                    raw_similarity=round(raw, 6),
                    filler_similarity=round(filler, 6),
                    best_template=best_index,
                )
            )
        return scores

    def score_audio(self, samples, *, sample_rate: int = SAMPLE_RATE) -> list[AcousticKWSScore]:
        if self.embedder is None:
            raise RuntimeError("no acoustic embedder configured; CPU-only Whisper encoder unavailable")
        embedding = self.embedder(samples)
        return self._score_embedding(embedding)

    def score_embedding(self, embedding) -> list[AcousticKWSScore]:
        return self._score_embedding(embedding)

    def find_matches(self, samples, *, threshold: float | None = None) -> list[AcousticKWSMatch]:
        cutoff = self.threshold if threshold is None else float(threshold)
        scores = self.score_audio(samples)
        matches = [
            AcousticKWSMatch(
                keyword=item.keyword,
                score=item.score,
                raw_similarity=item.raw_similarity,
                filler_similarity=item.filler_similarity,
                best_template=item.best_template,
            )
            for item in scores
            if item.score + 1e-12 >= cutoff
        ]
        matches.sort(key=lambda item: -item.score)
        return matches


class WhisperEncoderEmbedder:
    """CPU Whisper-encoder mean-pooled embedding extractor (lazy imports)."""

    def __init__(
        self,
        model,
        *,
        feature_extractor=None,
        sample_rate: int = SAMPLE_RATE,
        pool: str = "mean",
    ) -> None:
        self.model = model
        self.feature_extractor = feature_extractor
        self.sample_rate = int(sample_rate)
        self.pool = pool

    def _extractor(self):
        if self.feature_extractor is None:
            from faster_whisper.feature_extractor import FeatureExtractor  # lazy

            self.feature_extractor = FeatureExtractor()
        return self.feature_extractor

    @staticmethod
    def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
        data = np.asarray(samples, dtype=np.float32).reshape(-1)
        if source_rate == target_rate or data.size == 0:
            return data
        duration = data.size / float(source_rate)
        length = max(1, int(round(duration * target_rate)))
        source_positions = np.linspace(0.0, 1.0, num=data.size, endpoint=False)
        target_positions = np.linspace(0.0, 1.0, num=length, endpoint=False)
        return np.interp(target_positions, source_positions, data).astype(np.float32)

    def __call__(self, samples, *, sample_rate: int | None = None) -> np.ndarray:
        data = self._resample(
            np.asarray(samples, dtype=np.float32),
            int(sample_rate or self.sample_rate),
            SAMPLE_RATE,
        )
        features = self._extractor()(data)
        features = np.asarray(features, dtype=np.float32)
        if features.ndim == 2:
            frame_count = features.shape[-1]
            target_frames = 3000
            if frame_count < target_frames:
                pad_width = [(0, 0)] * (features.ndim - 1) + [(0, target_frames - frame_count)]
                features = np.pad(features, pad_width)
            elif frame_count > target_frames:
                features = features[..., :target_frames]
        encoded = self.model.encode(features)
        array = encoded.to_numpy() if hasattr(encoded, "to_numpy") else np.asarray(encoded)
        array = np.asarray(array, dtype=np.float32)
        if array.ndim == 3:
            array = array[0]
        if self.pool == "mean" and array.ndim == 2:
            return _normalize(array.mean(axis=0))
        return array


AcousticKWSScorer = AcousticKWS

__all__ = [
    "AcousticKWS",
    "AcousticKWSMatch",
    "AcousticKWSScore",
    "AcousticKWSScorer",
    "SAMPLE_RATE",
    "WhisperEncoderEmbedder",
]
