#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import compute_metrics
import rank_fusion


def parse_matrix_specs(values: Sequence[str]) -> List[Tuple[str, Path]]:
    specs: List[Tuple[str, Path]] = []
    seen = set()

    for raw in values:
        text = str(raw).strip()
        if not text or "=" not in text:
            raise ValueError("Each --matrix entry must be LABEL=PATH.")
        label_raw, path_raw = text.split("=", 1)
        label = rank_fusion.canonical_label(label_raw)
        path = Path(path_raw).expanduser()
        if label in seen:
            raise ValueError(f"Duplicate matrix label: {label}")
        seen.add(label)
        specs.append((label, path))

    if not specs:
        raise ValueError("At least one --matrix LABEL=PATH entry is required.")

    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate host-balanced metrics for rank-fusion combinations."
    )
    parser.add_argument(
        "--matrix",
        dest="matrices",
        action="append",
        required=True,
        help="Matrix input as LABEL=PATH. Repeat this argument for each method.",
    )
    parser.add_argument("--mapping", type=Path, required=True, help="Phage-host mapping CSV.")
    parser.add_argument(
        "--methods",
        nargs="*",
        default=None,
        help=(
            "Optional fusion components (LABEL or LABEL=WEIGHT). "
            "If omitted, all --matrix labels are used with weight=1."
        ),
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="*",
        default=None,
        help="Combination sizes to evaluate (default: 1..N).",
    )
    parser.add_argument(
        "--matrix-orientation",
        choices=["phage_by_host", "host_by_phage"],
        default="phage_by_host",
        help="Orientation of input score matrices (default: phage_by_host).",
    )
    parser.add_argument(
        "--gram-status",
        nargs="*",
        default=None,
        help=(
            "Optional gram_status filter values. "
            "Requires a gram_status column in the mapping CSV."
        ),
    )
    parser.add_argument("--hit-k", type=int, nargs="*", default=[1, 5, 10], help="Hit@K values (default: 1 5 10).")
    parser.add_argument("--fusion-method", choices=["rrf", "borda"], default="rrf", help="Fusion method.")
    parser.add_argument("--fusion-rrf-k", type=float, default=60.0, help="RRF k (used only for rrf).")
    parser.add_argument(
        "--phage-policy",
        choices=["intersection", "union"],
        default="intersection",
        help="How to combine per-method phage sets.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional CSV output path.")
    return parser.parse_args()


def _print_table(rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> None:
    table = [[str(row.get(col, "")) for col in columns] for row in rows]
    widths = [len(col) for col in columns]
    for row in table:
        for idx, value in enumerate(row):
            widths[idx] = max(widths[idx], len(value))

    def format_row(row: Sequence[str]) -> str:
        return " | ".join(value.ljust(widths[idx]) for idx, value in enumerate(row))

    print(format_row(columns))
    print("-+-".join("-" * width for width in widths))
    for row in table:
        print(format_row(row))


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def main() -> None:
    args = parse_args()

    matrix_specs = parse_matrix_specs(args.matrices)
    matrix_paths = dict(matrix_specs)

    if args.methods:
        components = rank_fusion.parse_fusion_components(args.methods)
    else:
        components = [(label, 1.0) for label, _ in matrix_specs]

    unknown_labels = [label for label, _ in components if label not in matrix_paths]
    if unknown_labels:
        raise ValueError(f"Fusion components reference missing matrix labels: {unknown_labels}")

    hit_ks = sorted({int(k) for k in args.hit_k if int(k) > 0})
    if not hit_ks:
        raise ValueError("At least one positive --hit-k value is required.")

    component_count = len(components)
    if args.sizes:
        sizes = sorted({int(k) for k in args.sizes if 1 <= int(k) <= component_count})
    else:
        sizes = list(range(1, component_count + 1))
    if not sizes:
        raise ValueError("No valid combination sizes to evaluate.")

    method_rankings = rank_fusion.load_method_rankings(
        matrix_paths,
        matrix_orientation=args.matrix_orientation,
    )

    phage_to_hosts_raw = compute_metrics.load_phage_host_pairs(
        args.mapping,
        gram_status_filter=args.gram_status,
    )

    rows: List[Dict[str, object]] = []

    for size in sizes:
        for combo in itertools.combinations(components, size):
            fused = rank_fusion.fuse_rankings(
                method_rankings=method_rankings,
                components=list(combo),
                fusion_method=args.fusion_method,
                rrf_k=args.fusion_rrf_k,
                phage_policy=args.phage_policy,
                return_scores=False,
            )

            filtered_mapping = compute_metrics.filter_mapping_to_matrix(
                phage_to_hosts_raw,
                phage_ids=fused.phage_ids,
                host_ids=fused.host_ids,
            )
            host_frequencies = compute_metrics.compute_host_frequencies(filtered_mapping)

            metrics = compute_metrics.compute_host_balanced_metrics(
                phage_ids=fused.phage_ids,
                host_ids=fused.host_ids,
                ranked_host_indices=fused.ranked_host_indices,
                phage_to_hosts=filtered_mapping,
                hit_ks=hit_ks,
                host_frequencies=host_frequencies,
            )

            labels = [label for label, _ in combo]
            weights = [weight for _, weight in combo]
            row: Dict[str, object] = {
                "size": size,
                "methods": "+".join(labels),
                "weights": "+".join(f"{label}={weight:g}" for label, weight in combo),
                "fusion_method": args.fusion_method,
                "fusion_rrf_k": args.fusion_rrf_k if args.fusion_method == "rrf" else "",
                "phage_policy": args.phage_policy,
                "evaluated_phages": int(metrics.get("evaluated_phages") or 0),
                "mrr": metrics.get("mrr"),
            }
            for k in hit_ks:
                row[f"hit@{k}"] = metrics.get(f"hit@{k}")
            rows.append(row)

    rows.sort(
        key=lambda row: (
            int(row["size"]),
            -(float(row["mrr"]) if row.get("mrr") is not None else -1.0),
            str(row["methods"]),
        )
    )

    output_rows: List[Dict[str, object]] = []
    for row in rows:
        formatted = dict(row)
        if formatted["mrr"] is not None:
            formatted["mrr"] = f"{float(formatted['mrr']):.6f}"
        else:
            formatted["mrr"] = ""
        for k in hit_ks:
            key = f"hit@{k}"
            value = formatted.get(key)
            formatted[key] = "" if value is None else f"{float(value):.6f}"
        output_rows.append(formatted)

    fieldnames = [
        "size",
        "methods",
        "weights",
        "fusion_method",
        "fusion_rrf_k",
        "phage_policy",
        "evaluated_phages",
        "mrr",
        *[f"hit@{k}" for k in hit_ks],
    ]

    if args.output is not None:
        _write_csv(args.output, output_rows, fieldnames)
        print(f"Wrote {args.output}")
    else:
        _print_table(output_rows, ["size", "methods", "mrr", *[f"hit@{k}" for k in hit_ks], "evaluated_phages"])


if __name__ == "__main__":
    main()
