#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np


EPS = 1e-9


@dataclass(frozen=True)
class NormalizationStats:
    mean: np.ndarray
    std: np.ndarray

    def validate(self) -> None:
        if self.mean.ndim != 1 or self.std.ndim != 1:
            raise ValueError("Normalization stats must be 1-D arrays.")
        if self.mean.shape != self.std.shape:
            raise ValueError("Normalization stats mean/std must have identical shape.")


def compute_zscore_stats(reference_embeddings: np.ndarray, eps: float = EPS) -> NormalizationStats:
    if reference_embeddings.ndim != 2:
        raise ValueError("reference_embeddings must be a 2-D array.")
    if reference_embeddings.shape[0] == 0:
        raise ValueError("reference_embeddings must contain at least one row.")

    mean = reference_embeddings.mean(axis=0)
    std = reference_embeddings.std(axis=0)
    std = np.maximum(std, float(eps))
    stats = NormalizationStats(mean=mean.astype(np.float64), std=std.astype(np.float64))
    stats.validate()
    return stats


def zscore_then_l2_normalize(
    embeddings: np.ndarray,
    stats: NormalizationStats,
    eps: float = EPS,
) -> np.ndarray:
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be a 2-D array.")
    stats.validate()
    if embeddings.shape[1] != stats.mean.shape[0]:
        raise ValueError("Embedding width does not match normalization stats width.")

    centered = (embeddings - stats.mean) / np.maximum(stats.std, float(eps))
    norms = np.linalg.norm(centered, ord=2, axis=1, keepdims=True)
    norms = np.maximum(norms, float(eps))
    return centered / norms


def cosine_similarity_matrix(phage_embeddings: np.ndarray, host_embeddings: np.ndarray) -> np.ndarray:
    if phage_embeddings.ndim != 2 or host_embeddings.ndim != 2:
        raise ValueError("phage_embeddings and host_embeddings must be 2-D arrays.")
    if phage_embeddings.shape[1] != host_embeddings.shape[1]:
        raise ValueError("phage_embeddings and host_embeddings must have the same width.")
    return phage_embeddings @ host_embeddings.T


def save_stats_npz(path: Path, stats: NormalizationStats) -> None:
    stats.validate()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=stats.mean, std=stats.std)


def load_stats_npz(path: Path) -> NormalizationStats:
    payload = np.load(path)
    if "mean" not in payload or "std" not in payload:
        raise ValueError(f"Stats file must contain 'mean' and 'std': {path}")
    stats = NormalizationStats(mean=np.asarray(payload["mean"], dtype=np.float64), std=np.asarray(payload["std"], dtype=np.float64))
    stats.validate()
    return stats
