#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import compute_metrics
import whiten_utils


SUPPORTED_EMBEDDING_SUFFIXES = {".pt"}


def _coerce_2d(array: np.ndarray, source: Path) -> np.ndarray:
    if array.ndim == 1:
        return array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"Expected 1-D or 2-D embedding array in {source}, got shape {array.shape}.")
    return array


def _parse_pt_payload(path: Path) -> Tuple[Sequence[str], np.ndarray]:
    import torch

    payload = torch.load(path, map_location="cpu")

    ids: Optional[Sequence[Any]] = None
    embeddings_obj: Any = payload

    if isinstance(payload, dict):
        ids = payload.get("ids") or payload.get("sample_ids") or payload.get("names")
        if ids is None:
            for key in ("sample_id", "id", "phage_id", "host_id"):
                if key in payload:
                    ids = [payload[key]]
                    break
        for key in ("embeddings", "embedding", "avg_embedding", "tensor"):
            if key in payload:
                embeddings_obj = payload[key]
                break
        else:
            if "mean" in payload and "std" in payload:
                raise ValueError(
                    f"{path} looks like a stats file, not embeddings. "
                    "Use --stats-in for stats and an embedding table for host/phage embeddings."
                )

    if isinstance(embeddings_obj, torch.Tensor):
        array = np.asarray(embeddings_obj.detach().cpu().float().tolist(), dtype=np.float64)
    elif isinstance(embeddings_obj, np.ndarray):
        array = embeddings_obj
    elif isinstance(embeddings_obj, (list, tuple)):
        rows = []
        for item in embeddings_obj:
            if isinstance(item, torch.Tensor):
                rows.append(np.asarray(item.detach().cpu().float().view(-1).tolist(), dtype=np.float64))
            else:
                rows.append(np.asarray(item, dtype=np.float64).reshape(-1))
        array = np.vstack(rows) if rows else np.empty((0, 0), dtype=np.float64)
    else:
        raise ValueError(f"Unsupported .pt payload type in {path}: {type(embeddings_obj)}")

    array = _coerce_2d(np.asarray(array, dtype=np.float64), path)

    if ids is None:
        ids_str = [str(i) for i in range(array.shape[0])]
    else:
        if isinstance(ids, (str, bytes)):
            ids = [ids]
        ids_str = [str(x).strip() for x in ids]
        if len(ids_str) != array.shape[0]:
            raise ValueError(f"ID count ({len(ids_str)}) does not match embedding rows ({array.shape[0]}) in {path}")

    return ids_str, array


def _validate_embeddings(ids: Sequence[str], embeddings: np.ndarray, source: Path) -> Tuple[List[str], np.ndarray]:
    ids_list = [str(x).strip() for x in ids]
    if any(not value for value in ids_list):
        raise ValueError(f"Encountered empty ID in embedding source: {source}")
    if len(set(ids_list)) != len(ids_list):
        raise ValueError(f"Duplicate IDs in embedding table: {source}")
    if embeddings.shape[0] != len(ids_list):
        raise ValueError(f"Embedding row count does not match IDs in {source}")
    if embeddings.shape[1] == 0:
        raise ValueError(f"Embedding width is zero in {source}")
    return ids_list, embeddings


def _load_embedding_file(path: Path) -> Tuple[List[str], np.ndarray]:
    suffix = path.suffix.lower()

    if suffix == ".pt":
        ids, embeddings = _parse_pt_payload(path)
    else:
        raise ValueError(f"Unsupported embedding format: {path}. Only .pt is supported.")

    return _validate_embeddings(ids, embeddings, path)


def _discover_embedding_files(directory: Path) -> List[Path]:
    files = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EMBEDDING_SUFFIXES
    )
    if not files:
        supported = ", ".join(sorted(SUPPORTED_EMBEDDING_SUFFIXES))
        raise ValueError(f"No embedding files found under directory {directory} (supported: {supported}).")
    return files


def _merge_embedding_tables(
    sources: Sequence[Tuple[Path, Sequence[str], np.ndarray]],
    *,
    source_path: Path,
) -> Tuple[List[str], np.ndarray]:
    all_ids: List[str] = []
    all_embeddings: List[np.ndarray] = []
    seen_ids: Dict[str, Path] = {}
    embedding_width: Optional[int] = None

    for file_path, ids, embeddings in sources:
        if embedding_width is None:
            embedding_width = int(embeddings.shape[1])
        elif int(embeddings.shape[1]) != embedding_width:
            raise ValueError(
                "Embedding width mismatch across files in directory "
                f"{source_path}: expected {embedding_width}, got {embeddings.shape[1]} in {file_path}"
            )

        for row_idx, embedding_id in enumerate(ids):
            if embedding_id in seen_ids:
                raise ValueError(
                    "Duplicate embedding ID across directory inputs: "
                    f"'{embedding_id}' appears in both {seen_ids[embedding_id]} and {file_path}"
                )
            seen_ids[embedding_id] = file_path
            all_ids.append(embedding_id)
            all_embeddings.append(embeddings[row_idx])

    if not all_embeddings:
        raise ValueError(f"No embeddings loaded from directory {source_path}.")

    merged = np.vstack(all_embeddings).astype(np.float64, copy=False)
    return _validate_embeddings(all_ids, merged, source_path)


def load_embeddings(path: Path) -> Tuple[List[str], np.ndarray]:
    if path.is_dir():
        files = _discover_embedding_files(path)
        loaded = [(file_path, *_load_embedding_file(file_path)) for file_path in files]
        return _merge_embedding_tables(loaded, source_path=path)

    if not path.is_file():
        raise ValueError(f"Embedding path does not exist or is not a file/directory: {path}")

    return _load_embedding_file(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute phage-host cosine similarity after z-scoring on a reference set and L2 normalization. "
            "Reference choices: hosts_only, hosts_plus_bank, bank_only."
        )
    )
    parser.add_argument(
        "--host-embeddings",
        type=Path,
        required=True,
        help="Host embedding .pt file or directory of .pt files.",
    )
    parser.add_argument(
        "--phage-embeddings",
        type=Path,
        required=True,
        help="Phage embedding .pt file or directory of .pt files.",
    )
    parser.add_argument(
        "--reference-mode",
        choices=["hosts_only", "hosts_plus_bank", "bank_only"],
        required=True,
        help="Which embedding set defines z-scoring statistics.",
    )
    parser.add_argument(
        "--bank-embeddings",
        type=Path,
        default=None,
        help="External phage bank embedding .pt file or directory of .pt files. Required for hosts_plus_bank and bank_only unless --stats-in is provided.",
    )
    parser.add_argument(
        "--stats-in",
        type=Path,
        default=None,
        help="Optional precomputed stats NPZ (mean/std). If provided, --reference-mode and --bank-embeddings are ignored.",
    )
    parser.add_argument("--stats-out", type=Path, default=None, help="Optional output NPZ for computed stats.")
    parser.add_argument("--eps", type=float, default=1e-9, help="Numerical stability constant.")
    parser.add_argument("--output", type=Path, required=True, help="Output phage x host score matrix CSV.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    host_ids, host_embeddings = load_embeddings(args.host_embeddings)
    phage_ids, phage_embeddings = load_embeddings(args.phage_embeddings)

    if host_embeddings.shape[1] != phage_embeddings.shape[1]:
        raise ValueError(
            "Host and phage embedding widths differ: "
            f"{host_embeddings.shape[1]} vs {phage_embeddings.shape[1]}"
        )

    if args.stats_in is not None:
        stats = whiten_utils.load_stats_npz(args.stats_in)
    else:
        reference_embeddings: np.ndarray
        if args.reference_mode == "hosts_only":
            reference_embeddings = host_embeddings
        elif args.reference_mode == "hosts_plus_bank":
            if args.bank_embeddings is None:
                raise ValueError("--bank-embeddings is required when --reference-mode hosts_plus_bank.")
            _bank_ids, bank_embeddings = load_embeddings(args.bank_embeddings)
            if bank_embeddings.shape[1] != host_embeddings.shape[1]:
                raise ValueError("Bank embedding width does not match host/phage embedding width.")
            reference_embeddings = np.vstack([host_embeddings, bank_embeddings])
        elif args.reference_mode == "bank_only":
            if args.bank_embeddings is None:
                raise ValueError("--bank-embeddings is required when --reference-mode bank_only.")
            _bank_ids, bank_embeddings = load_embeddings(args.bank_embeddings)
            if bank_embeddings.shape[1] != host_embeddings.shape[1]:
                raise ValueError("Bank embedding width does not match host/phage embedding width.")
            reference_embeddings = bank_embeddings
        else:
            raise ValueError(f"Unsupported reference mode: {args.reference_mode}")

        stats = whiten_utils.compute_zscore_stats(reference_embeddings, eps=args.eps)

    if stats.mean.shape[0] != host_embeddings.shape[1]:
        raise ValueError("Normalization stats width does not match embedding width.")

    host_norm = whiten_utils.zscore_then_l2_normalize(host_embeddings, stats, eps=args.eps)
    phage_norm = whiten_utils.zscore_then_l2_normalize(phage_embeddings, stats, eps=args.eps)
    scores = whiten_utils.cosine_similarity_matrix(phage_norm, host_norm)

    if args.stats_out is not None:
        whiten_utils.save_stats_npz(args.stats_out, stats)

    compute_metrics.write_score_matrix(
        args.output,
        phage_ids=phage_ids,
        host_ids=host_ids,
        scores=scores,
    )

    print(f"Hosts: {len(host_ids)}")
    print(f"Phages: {len(phage_ids)}")
    print(f"Embedding width: {host_embeddings.shape[1]}")
    print(f"Reference mode: {args.reference_mode}")
    print(f"Wrote: {args.output}")
    if args.stats_out is not None:
        print(f"Stats: {args.stats_out}")


if __name__ == "__main__":
    main()
