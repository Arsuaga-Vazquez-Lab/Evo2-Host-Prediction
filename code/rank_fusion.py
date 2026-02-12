#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import compute_metrics


ALIAS_TO_KEY = {
    "vhm": "virhostmatcher",
    "virhostmatcher": "virhostmatcher",
    "wish": "wish",
    "phist": "phist",
    "blastn": "blastn",
    "evo2": "evo2",
}


@dataclass
class MethodRanking:
    label: str
    host_ids: List[str]
    phage_ids: List[str]
    ranked_host_indices: np.ndarray


@dataclass
class FusedRanking:
    host_ids: List[str]
    phage_ids: List[str]
    ranked_host_indices: np.ndarray
    scores: Optional[np.ndarray]


def _norm_key(text: str) -> str:
    return "".join(ch for ch in str(text).strip().lower() if ch.isalnum())


def canonical_label(label: str) -> str:
    key = _norm_key(label)
    return ALIAS_TO_KEY.get(key, str(label).strip())


def parse_fusion_components(components: Sequence[str]) -> List[Tuple[str, float]]:
    parsed: List[Tuple[str, float]] = []
    seen = set()

    for raw in components:
        text = str(raw).strip()
        if not text:
            continue

        if "=" in text:
            label_text, weight_text = text.split("=", 1)
            label = canonical_label(label_text)
            try:
                weight = float(weight_text.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid weight in fusion component: {raw}") from exc
        else:
            label = canonical_label(text)
            weight = 1.0

        if weight < 0:
            raise ValueError(f"Fusion weight must be >= 0 for component '{label}'.")
        if weight == 0:
            continue
        if label in seen:
            raise ValueError(f"Duplicate fusion component label: {label}")

        seen.add(label)
        parsed.append((label, weight))

    if not parsed:
        raise ValueError("No valid fusion components were provided.")

    return parsed


def _align_rankings_to_hosts(ranked_host_indices: np.ndarray, old_hosts: Sequence[str], new_hosts: Sequence[str]) -> np.ndarray:
    old_to_new = {host: idx for idx, host in enumerate(new_hosts)}
    remap = np.array([old_to_new[host] for host in old_hosts], dtype=np.int64)
    return remap[ranked_host_indices]


def load_method_rankings(
    matrix_paths: Mapping[str, Path],
    *,
    matrix_orientation: str = "phage_by_host",
) -> Dict[str, MethodRanking]:
    method_rankings: Dict[str, MethodRanking] = {}

    canonical_hosts: Optional[List[str]] = None
    canonical_host_set: Optional[set[str]] = None

    for label, path in matrix_paths.items():
        host_ids, phage_ids, scores = compute_metrics.load_score_matrix(path, orientation=matrix_orientation)
        ranking = compute_metrics.build_ranked_host_indices(scores)

        if canonical_hosts is None:
            canonical_hosts = list(host_ids)
            canonical_host_set = set(canonical_hosts)
        else:
            assert canonical_host_set is not None
            if set(host_ids) != canonical_host_set:
                raise ValueError(
                    "All fusion matrices must contain the same host set. "
                    f"Mismatch detected for method '{label}'."
                )
            if host_ids != canonical_hosts:
                ranking = _align_rankings_to_hosts(ranking, old_hosts=host_ids, new_hosts=canonical_hosts)
                host_ids = canonical_hosts

        method_rankings[label] = MethodRanking(
            label=label,
            host_ids=list(host_ids),
            phage_ids=list(phage_ids),
            ranked_host_indices=ranking,
        )

    return method_rankings


def _resolve_phage_ids(phage_lists: Sequence[Sequence[str]], policy: str) -> List[str]:
    if policy not in {"intersection", "union"}:
        raise ValueError("policy must be 'intersection' or 'union'.")
    if not phage_lists:
        return []

    if policy == "intersection":
        common = set(phage_lists[0])
        for ids in phage_lists[1:]:
            common.intersection_update(ids)
        return [phage_id for phage_id in phage_lists[0] if phage_id in common]

    seen = set()
    ordered: List[str] = []
    for ids in phage_lists:
        for phage_id in ids:
            if phage_id in seen:
                continue
            seen.add(phage_id)
            ordered.append(phage_id)
    return ordered


def _fuse_single(
    per_method_rankings: Sequence[Optional[np.ndarray]],
    weights: Sequence[float],
    *,
    num_hosts: int,
    fusion_method: str,
    rrf_k: float,
) -> np.ndarray:
    if fusion_method not in {"rrf", "borda"}:
        raise ValueError("fusion_method must be 'rrf' or 'borda'.")

    scores = np.zeros(num_hosts, dtype=np.float64)

    for method_ranking, weight in zip(per_method_rankings, weights):
        if method_ranking is None:
            continue

        if fusion_method == "rrf":
            ranks = np.arange(1, num_hosts + 1, dtype=np.float64)
            scores[method_ranking] += float(weight) / (float(rrf_k) + ranks)
        else:
            points = np.arange(num_hosts, 0, -1, dtype=np.float64)
            scores[method_ranking] += float(weight) * points

    return scores


def fuse_rankings(
    *,
    method_rankings: Mapping[str, MethodRanking],
    components: Sequence[Tuple[str, float]],
    fusion_method: str = "rrf",
    rrf_k: float = 60.0,
    phage_policy: str = "intersection",
    return_scores: bool = False,
) -> FusedRanking:
    if not components:
        raise ValueError("At least one fusion component is required.")

    labels = [label for label, _ in components]
    missing = [label for label in labels if label not in method_rankings]
    if missing:
        raise ValueError(f"Missing method rankings for labels: {missing}")

    ordered_methods = [method_rankings[label] for label in labels]
    canonical_hosts = ordered_methods[0].host_ids
    num_hosts = len(canonical_hosts)

    phage_lists = [method.phage_ids for method in ordered_methods]
    fused_phage_ids = _resolve_phage_ids(phage_lists, policy=phage_policy)
    if not fused_phage_ids:
        raise ValueError("No phages left after applying phage policy.")

    method_index: List[Dict[str, int]] = [
        {phage_id: idx for idx, phage_id in enumerate(method.phage_ids)}
        for method in ordered_methods
    ]

    fused_rankings = np.zeros((len(fused_phage_ids), num_hosts), dtype=np.int64)
    fused_scores = np.zeros((len(fused_phage_ids), num_hosts), dtype=np.float64) if return_scores else None
    weights = [float(weight) for _, weight in components]

    for row_idx, phage_id in enumerate(fused_phage_ids):
        per_method = []
        for method, idx_lookup in zip(ordered_methods, method_index):
            idx = idx_lookup.get(phage_id)
            per_method.append(None if idx is None else method.ranked_host_indices[idx])

        score_row = _fuse_single(
            per_method,
            weights,
            num_hosts=num_hosts,
            fusion_method=fusion_method,
            rrf_k=rrf_k,
        )

        fused_rankings[row_idx] = np.argsort(-score_row, kind="stable")
        if fused_scores is not None:
            fused_scores[row_idx] = score_row

    return FusedRanking(
        host_ids=list(canonical_hosts),
        phage_ids=fused_phage_ids,
        ranked_host_indices=fused_rankings,
        scores=fused_scores,
    )


def write_fused_score_matrix(output_path: Path, fused: FusedRanking) -> None:
    if fused.scores is None:
        raise ValueError("Fused scores were not retained. Call fuse_rankings(..., return_scores=True).")
    compute_metrics.write_score_matrix(
        output_path,
        phage_ids=fused.phage_ids,
        host_ids=fused.host_ids,
        scores=fused.scores,
    )
