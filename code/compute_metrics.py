#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


PHAGE_COLUMN_CANDIDATES = ("phage_id", "virus_id", "virus", "phage")
HOST_COLUMN_CANDIDATES = ("host_id", "host_tax_id", "host")


def _normalize_text(value: object) -> str:
    return str(value).strip()


def _lower_index(columns: Sequence[str]) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for col in columns:
        lookup[_normalize_text(col).lower()] = str(col)
    return lookup


def _pick_column(
    columns: Sequence[str],
    explicit: Optional[str],
    candidates: Sequence[str],
    *,
    kind: str,
) -> str:
    available = _lower_index(columns)
    if explicit is not None:
        key = explicit.strip().lower()
        if key not in available:
            raise ValueError(f"Requested {kind} column '{explicit}' not found in mapping CSV.")
        return available[key]

    for name in candidates:
        if name in available:
            return available[name]

    raise ValueError(
        f"Unable to infer {kind} column from mapping CSV. "
        f"Tried candidates: {', '.join(candidates)}"
    )


def normalize_gram_status_filter(values: Optional[Sequence[str]]) -> Optional[Set[str]]:
    if values is None:
        return None
    normalized = {
        _normalize_text(value).lower()
        for value in values
        if _normalize_text(value)
    }
    if not normalized:
        return None
    if normalized & {"all", "any", "both", "combined"}:
        return None
    return normalized


def load_score_matrix(
    csv_path: Path,
    *,
    orientation: str = "phage_by_host",
) -> Tuple[List[str], List[str], np.ndarray]:
    """Load score matrix from CSV.

    Returns:
        host_ids, phage_ids, scores (shape: [num_phages, num_hosts]).
    """
    if orientation not in {"phage_by_host", "host_by_phage"}:
        raise ValueError("orientation must be 'phage_by_host' or 'host_by_phage'.")

    table = pd.read_csv(csv_path)
    if table.shape[1] < 2:
        raise ValueError(f"Matrix must have at least one ID column and one score column: {csv_path}")

    row_ids = table.iloc[:, 0].map(_normalize_text).tolist()
    col_ids = [_normalize_text(col) for col in table.columns[1:]]

    if len(set(row_ids)) != len(row_ids):
        raise ValueError(f"Duplicate row IDs in matrix: {csv_path}")
    if len(set(col_ids)) != len(col_ids):
        raise ValueError(f"Duplicate column IDs in matrix: {csv_path}")

    score_df = table.iloc[:, 1:].apply(pd.to_numeric, errors="raise")
    values = score_df.to_numpy(dtype=np.float64)

    if orientation == "phage_by_host":
        phage_ids = row_ids
        host_ids = col_ids
        scores = values
    else:
        host_ids = row_ids
        phage_ids = col_ids
        scores = values.T

    if scores.shape != (len(phage_ids), len(host_ids)):
        raise RuntimeError("Internal matrix shape mismatch after orientation handling.")

    return host_ids, phage_ids, scores


def write_score_matrix(
    output_path: Path,
    *,
    phage_ids: Sequence[str],
    host_ids: Sequence[str],
    scores: np.ndarray,
    float_format: str = "%.10g",
) -> None:
    if scores.shape != (len(phage_ids), len(host_ids)):
        raise ValueError("scores shape must equal (len(phage_ids), len(host_ids)).")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(scores, index=list(phage_ids), columns=list(host_ids))
    frame.index.name = "phage_id"
    frame.to_csv(output_path, float_format=float_format)


def load_phage_host_pairs(
    csv_path: Path,
    *,
    phage_column: Optional[str] = None,
    host_column: Optional[str] = None,
    gram_status_filter: Optional[Sequence[str]] = None,
) -> Dict[str, Set[str]]:
    table = pd.read_csv(csv_path, dtype=str)
    if table.empty:
        raise ValueError(f"Mapping CSV is empty: {csv_path}")

    phage_col = _pick_column(table.columns.tolist(), phage_column, PHAGE_COLUMN_CANDIDATES, kind="phage")
    host_col = _pick_column(table.columns.tolist(), host_column, HOST_COLUMN_CANDIDATES, kind="host")

    allowed_status = normalize_gram_status_filter(gram_status_filter)
    if allowed_status is not None:
        available = _lower_index(table.columns.tolist())
        if "gram_status" not in available:
            raise ValueError(
                "Requested gram_status filtering, but the mapping CSV has no 'gram_status' column. "
                "Use a mapping table that includes gram_status, or omit --gram-status when using "
                "gram-specific mapping files (for example, gram_neg_phage_host_pairs.csv)."
            )
        gram_col = available["gram_status"]
        mask = table[gram_col].fillna("").map(lambda x: _normalize_text(x).lower()).isin(allowed_status)
        table = table.loc[mask]

    mapping: MutableMapping[str, Set[str]] = defaultdict(set)
    for _, row in table[[phage_col, host_col]].iterrows():
        phage_id = _normalize_text(row[phage_col])
        host_id = _normalize_text(row[host_col])
        if not phage_id or not host_id:
            continue
        mapping[phage_id].add(host_id)

    return dict(mapping)


def filter_mapping_to_matrix(
    phage_to_hosts: Mapping[str, Set[str]],
    *,
    phage_ids: Sequence[str],
    host_ids: Sequence[str],
) -> Dict[str, Set[str]]:
    phage_set = set(phage_ids)
    host_set = set(host_ids)
    filtered: Dict[str, Set[str]] = {}

    for phage_id, hosts in phage_to_hosts.items():
        if phage_id not in phage_set:
            continue
        overlap = set(hosts) & host_set
        if overlap:
            filtered[phage_id] = overlap

    return filtered


def build_ranked_host_indices(scores: np.ndarray) -> np.ndarray:
    """Return host rankings for each phage, descending by score."""
    if scores.ndim != 2:
        raise ValueError("scores must be a 2-D array.")
    if scores.shape[0] == 0 or scores.shape[1] == 0:
        raise ValueError("scores must have at least one phage and one host.")
    # Stable tie handling is required to match the original SAE metric script,
    # which used Python's stable sort when ranking hosts for each phage.
    return np.argsort(-scores, axis=1, kind="stable")


def compute_host_frequencies(phage_to_hosts: Mapping[str, Set[str]]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for hosts in phage_to_hosts.values():
        counts.update(hosts)
    return dict(counts)


def compute_host_balanced_metrics(
    *,
    phage_ids: Sequence[str],
    host_ids: Sequence[str],
    ranked_host_indices: np.ndarray,
    phage_to_hosts: Mapping[str, Set[str]],
    hit_ks: Sequence[int],
    host_frequencies: Optional[Mapping[str, int]] = None,
) -> Dict[str, Optional[float]]:
    if ranked_host_indices.shape != (len(phage_ids), len(host_ids)):
        raise ValueError("ranked_host_indices shape does not match phage_ids/host_ids lengths.")

    valid_hit_ks = sorted({int(k) for k in hit_ks if int(k) > 0})
    max_k = max(valid_hit_ks, default=0)

    host_id_to_index = {host_id: idx for idx, host_id in enumerate(host_ids)}

    total_weight = 0.0
    weighted_mrr = 0.0
    weighted_hits = {k: 0.0 for k in valid_hit_ks}
    evaluated = 0

    def phage_weight(target_hosts: Set[str]) -> float:
        if not host_frequencies:
            return 1.0
        host_weights: List[float] = []
        for host_id in target_hosts:
            freq = float(host_frequencies.get(host_id, 1))
            if freq <= 0.0:
                freq = 1.0
            host_weights.append(1.0 / freq)
        if not host_weights:
            return 1.0
        return float(sum(host_weights) / len(host_weights))

    for phage_idx, phage_id in enumerate(phage_ids):
        target_hosts = phage_to_hosts.get(phage_id)
        if not target_hosts:
            continue

        target_indices = {host_id_to_index[h] for h in target_hosts if h in host_id_to_index}
        if not target_indices:
            continue

        order = ranked_host_indices[phage_idx]
        best_rank: Optional[int] = None
        for rank, host_idx in enumerate(order, start=1):
            if int(host_idx) in target_indices:
                best_rank = rank
                break

        if best_rank is None:
            continue

        weight = phage_weight(target_hosts)
        evaluated += 1
        total_weight += weight
        weighted_mrr += weight * (1.0 / float(best_rank))

        if max_k > 0:
            for k in valid_hit_ks:
                if best_rank <= k:
                    weighted_hits[k] += weight

    result: Dict[str, Optional[float]] = {
        "evaluated_phages": float(evaluated),
        "mrr": None,
    }
    for k in valid_hit_ks:
        result[f"hit@{k}"] = None

    if total_weight > 0.0:
        result["mrr"] = weighted_mrr / total_weight
        for k in valid_hit_ks:
            result[f"hit@{k}"] = weighted_hits[k] / total_weight

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute host-balanced MRR/Hit@K from a phage-host score matrix and phage-host mapping."
    )
    parser.add_argument("--matrix", type=Path, required=True, help="Score matrix CSV.")
    parser.add_argument("--mapping", type=Path, required=True, help="Phage-host mapping CSV.")
    parser.add_argument(
        "--matrix-orientation",
        choices=["phage_by_host", "host_by_phage"],
        default="phage_by_host",
        help="Matrix orientation in CSV (default: phage_by_host).",
    )
    parser.add_argument(
        "--gram-status",
        nargs="*",
        default=None,
        help=(
            "Optional gram_status values to filter mapping rows. "
            "Requires a gram_status column in the mapping CSV."
        ),
    )
    parser.add_argument(
        "--hit-k",
        type=int,
        nargs="*",
        default=[1, 5, 10],
        help="Hit@K values (default: 1 5 10).",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hit_ks = sorted({int(k) for k in args.hit_k if int(k) > 0})
    if not hit_ks:
        raise ValueError("At least one positive --hit-k value is required.")

    host_ids, phage_ids, scores = load_score_matrix(
        args.matrix,
        orientation=args.matrix_orientation,
    )
    ranked = build_ranked_host_indices(scores)

    raw_mapping = load_phage_host_pairs(
        args.mapping,
        gram_status_filter=args.gram_status,
    )
    phage_to_hosts = filter_mapping_to_matrix(
        raw_mapping,
        phage_ids=phage_ids,
        host_ids=host_ids,
    )
    host_frequencies = compute_host_frequencies(phage_to_hosts)

    metrics = compute_host_balanced_metrics(
        phage_ids=phage_ids,
        host_ids=host_ids,
        ranked_host_indices=ranked,
        phage_to_hosts=phage_to_hosts,
        hit_ks=hit_ks,
        host_frequencies=host_frequencies,
    )

    payload = {
        "matrix": str(args.matrix),
        "mapping": str(args.mapping),
        "matrix_orientation": args.matrix_orientation,
        "gram_status": args.gram_status or [],
        "evaluated_phages": int(metrics.get("evaluated_phages") or 0),
        "mrr": metrics.get("mrr"),
    }
    for k in hit_ks:
        payload[f"hit@{k}"] = metrics.get(f"hit@{k}")

    print(json.dumps(payload, indent=2, sort_keys=True))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
