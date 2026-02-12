#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np


DEFAULT_WINDOW_SIZE = 8192
DEFAULT_OVERLAP = 2048
SUPPORTED_FASTA_SUFFIXES = (".fa", ".fasta", ".fna")


@dataclass(frozen=True)
class SequenceRecord:
    seq_id: str
    sequence: str


@dataclass(frozen=True)
class EmbedSettings:
    model: str
    layer: str
    max_length: int
    stride: int
    window_batch_size: int
    dna_only: bool
    use_mixed_precision: bool
    allow_tf32: bool
    device: Optional[str]


def parse_fasta(path: Path) -> Iterator[SequenceRecord]:
    seq_id: Optional[str] = None
    chunks: List[str] = []

    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if seq_id is not None:
                    yield SequenceRecord(seq_id=seq_id, sequence="".join(chunks))
                seq_id = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)

    if seq_id is not None:
        yield SequenceRecord(seq_id=seq_id, sequence="".join(chunks))


def _coerce_bool(value: object, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean from value: {value!r}")


def _sanitize_layer_name(layer: str) -> str:
    text = str(layer).strip()
    safe = []
    for char in text:
        if char.isalnum() or char in {"_", "-", "."}:
            safe.append(char)
        else:
            safe.append("_")
    return "".join(safe) or "layer"


def _clean_sequence(sequence: str, dna_only: bool) -> str:
    stripped = "".join(sequence.split())
    if not dna_only:
        return stripped
    cleaned = stripped.upper()
    return "".join(base for base in cleaned if base in {"A", "C", "G", "T"})


def get_window_coords(length: int, window_size: int, overlap: int) -> List[Tuple[int, int]]:
    if length <= 0:
        return []
    if length <= window_size:
        return [(0, length)]

    stride = window_size - overlap
    if stride <= 0:
        raise ValueError("window_size must be greater than overlap")

    positions: List[Tuple[int, int]] = []
    pos = 0
    while pos < length:
        end = min(pos + window_size, length)
        positions.append((pos, end))
        if end >= length:
            break
        pos += stride
    return positions


def write_windows(
    *,
    records: Sequence[SequenceRecord],
    sample_id: str,
    output_fasta: Path,
    output_manifest: Path,
    window_size: int,
    overlap: int,
) -> int:
    output_fasta.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)

    window_count = 0
    with output_fasta.open("w") as fasta_handle, output_manifest.open("w", newline="") as manifest_handle:
        writer = csv.writer(manifest_handle)
        writer.writerow(["sample_id", "contig_id", "window_id", "start", "end", "window_length"])

        for record in records:
            coords = get_window_coords(len(record.sequence), window_size=window_size, overlap=overlap)
            for idx, (start, end) in enumerate(coords, start=1):
                window_id = f"{sample_id}__{record.seq_id}__w{idx:04d}__{start}_{end}"
                fasta_handle.write(f">{window_id}\n{record.sequence[start:end]}\n")
                writer.writerow([sample_id, record.seq_id, window_id, start, end, end - start])
                window_count += 1

    return window_count


def discover_fastas(input_dir: Path, suffixes: Sequence[str], recursive: bool) -> List[Path]:
    suffix_set = {suffix.lower() for suffix in suffixes}
    candidates = input_dir.rglob("*") if recursive else input_dir.glob("*")
    files = sorted(path for path in candidates if path.is_file())
    return [path for path in files if path.suffix.lower() in suffix_set]


def _parse_embed_settings(config: Mapping[str, object], window_size: int, overlap: int) -> EmbedSettings:
    embed_raw = dict(config.get("embed") or {})

    model = str(embed_raw.get("model", "evo2_7b"))

    layer = embed_raw.get("layer")
    if layer is None:
        layers = embed_raw.get("layers")
        if isinstance(layers, (list, tuple)) and layers:
            layer = str(layers[0])
        elif isinstance(layers, str):
            layer = layers
        else:
            layer = "blocks.24"
    layer = str(layer).strip()
    if not layer:
        raise ValueError("embed.layer must be non-empty.")

    max_length = int(embed_raw.get("max_length") or embed_raw.get("context_length") or window_size)
    if max_length <= 0:
        raise ValueError("embed.max_length/context_length must be > 0")

    stride_default = window_size - overlap
    stride = int(embed_raw.get("stride") or stride_default)
    if stride <= 0 or stride > max_length:
        raise ValueError("embed.stride must be in [1, max_length]")

    window_batch_size = int(embed_raw.get("window_batch_size", 6))
    if window_batch_size <= 0:
        raise ValueError("embed.window_batch_size must be > 0")

    return EmbedSettings(
        model=model,
        layer=layer,
        max_length=max_length,
        stride=stride,
        window_batch_size=window_batch_size,
        dna_only=_coerce_bool(embed_raw.get("dna_only"), default=True),
        use_mixed_precision=_coerce_bool(embed_raw.get("use_mixed_precision"), default=False),
        allow_tf32=_coerce_bool(embed_raw.get("allow_tf32"), default=False),
        device=(None if embed_raw.get("device") is None else str(embed_raw.get("device"))),
    )


def _tokenize_sequence(tokenizer, sequence: str, dna_only: bool):
    import torch

    cleaned = _clean_sequence(sequence, dna_only=dna_only)
    token_ids = tokenizer.tokenize(cleaned)
    if isinstance(token_ids, torch.Tensor):
        tensor = token_ids.to(dtype=torch.long, device="cpu")
    else:
        tensor = torch.as_tensor(token_ids, dtype=torch.long)
    if tensor.ndim != 1:
        tensor = tensor.view(-1)
    return tensor.contiguous(), cleaned


def _run_model(model, batch_input, layer: str, device: str, use_mixed_precision: bool):
    import torch
    from contextlib import nullcontext

    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        if device == "cuda" and use_mixed_precision
        else nullcontext()
    )
    with torch.inference_mode(), autocast_ctx:
        _, embeddings = model(batch_input, return_embeddings=True, layer_names=[layer])
    if layer not in embeddings:
        raise RuntimeError(f"Model output does not contain requested layer '{layer}'")
    tensor = embeddings[layer]
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 3:
        raise RuntimeError(f"Unexpected embedding tensor shape: {tuple(tensor.shape)}")
    return tensor


def _compute_record_embedding(record: SequenceRecord, model, tokenizer, settings: EmbedSettings, device: str) -> Tuple[np.ndarray, int]:
    import torch

    token_ids, cleaned = _tokenize_sequence(tokenizer, record.sequence, dna_only=settings.dna_only)
    if token_ids.numel() == 0:
        raise ValueError(f"Record {record.seq_id} produced zero tokens after cleaning.")

    seq_len = int(token_ids.shape[0])
    windows = get_window_coords(seq_len, window_size=settings.max_length, overlap=settings.max_length - settings.stride)

    running_sum = None
    total_tokens = 0
    previous_end = 0

    batch_start = 0
    while batch_start < len(windows):
        start_i, end_i = windows[batch_start]
        base_len = max(0, end_i - start_i)
        if base_len <= 0:
            batch_start += 1
            continue

        same_len_windows = [windows[batch_start]]
        batch_idx = batch_start + 1
        while (
            batch_idx < len(windows)
            and len(same_len_windows) < settings.window_batch_size
            and (windows[batch_idx][1] - windows[batch_idx][0]) == base_len
        ):
            same_len_windows.append(windows[batch_idx])
            batch_idx += 1

        slices = [token_ids[s:e] for s, e in same_len_windows]
        batch_tokens = torch.stack(slices, dim=0)
        if device == "cuda":
            batch_tokens = batch_tokens.pin_memory()
        batch_tokens = batch_tokens.to(device, non_blocking=(device == "cuda"))

        batch_embeddings = _run_model(
            model,
            batch_tokens,
            layer=settings.layer,
            device=device,
            use_mixed_precision=settings.use_mixed_precision,
        )

        for window_idx, (start, end) in enumerate(same_len_windows):
            tensor = batch_embeddings[window_idx].detach()
            valid_length = end - start
            seq_window_len = int(tensor.shape[0])
            if valid_length > seq_window_len:
                valid_length = seq_window_len

            overlap = max(0, previous_end - start)
            if overlap >= seq_window_len:
                continue
            if overlap > 0:
                start += overlap
                valid_length = min(valid_length, seq_window_len - overlap)

            window_slice = tensor[overlap : overlap + valid_length].to(dtype=torch.float32, device="cpu")
            window_sum = np.asarray(window_slice.sum(dim=0).tolist(), dtype=np.float64)

            if running_sum is None:
                running_sum = window_sum
            else:
                running_sum += window_sum

            total_tokens += int(valid_length)
            previous_end = max(previous_end, start + valid_length)

        batch_start += len(same_len_windows)

    if running_sum is None or total_tokens == 0:
        raise RuntimeError(f"No embeddings accumulated for record {record.seq_id}")

    return running_sum / float(total_tokens), total_tokens


def _save_embedding_pt(path: Path, *, sample_id: str, layer: str, embedding: np.ndarray) -> None:
    import torch

    payload = {
        "sample_id": sample_id,
        "layer": layer,
        "embedding": torch.tensor(np.asarray(embedding, dtype=np.float32).tolist(), dtype=torch.float32),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone Evo2 genome embedding pipeline. "
            "Generate 8k/2k windows by default, run Evo2 directly, and save .pt embeddings."
        )
    )
    parser.add_argument("--config", type=Path, required=True, help="JSON config file.")
    parser.add_argument("--window-only", action="store_true", help="Only generate window FASTA/manifest files.")
    parser.add_argument("--limit", type=int, default=None, help="Optional override for number of FASTA files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text())

    input_fasta_dir = Path(config["input_fasta_dir"]).expanduser()
    output_dir = Path(config["output_dir"]).expanduser()
    recursive = _coerce_bool(config.get("recursive"), default=True)
    suffixes = config.get("fasta_suffixes", list(SUPPORTED_FASTA_SUFFIXES))

    window_size = int(config.get("window_size", DEFAULT_WINDOW_SIZE))
    overlap = int(config.get("overlap", DEFAULT_OVERLAP))
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if overlap < 0 or overlap >= window_size:
        raise ValueError("overlap must be >= 0 and smaller than window_size")

    embed_settings = _parse_embed_settings(config, window_size=window_size, overlap=overlap)

    per_sample_template = str(config.get("pooled_embedding_path_template", "{output_dir}/genome_embeddings/{sample_id}.pt"))
    if "pooled_embedding_table_pt" in config or "pooled_embedding_table_csv" in config:
        raise ValueError(
            "Pooled embedding table outputs are not supported. "
            "The pipeline writes per-sample .pt files only."
        )

    fasta_files = discover_fastas(input_fasta_dir, suffixes=suffixes, recursive=recursive)
    if args.limit is not None and args.limit > 0:
        fasta_files = fasta_files[: args.limit]
    if not fasta_files:
        raise ValueError(f"No FASTA files found under {input_fasta_dir}")

    model = None
    tokenizer = None
    device = "cpu"

    if not args.window_only:
        import torch
        from evo2 import Evo2

        device = embed_settings.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = embed_settings.allow_tf32
            torch.backends.cudnn.allow_tf32 = embed_settings.allow_tf32

        print(f"Loading {embed_settings.model} ({embed_settings.layer}) on {device}")
        model = Evo2(embed_settings.model)
        try:
            model.eval()
        except AttributeError:
            pass
        tokenizer = model.tokenizer

    embedded_count = 0

    for fasta_path in fasta_files:
        sample_id = fasta_path.stem
        sample_dir = output_dir / "samples" / sample_id
        windows_fasta = sample_dir / "windows.fasta"
        windows_manifest = sample_dir / "windows_manifest.csv"

        records = list(parse_fasta(fasta_path))
        if not records:
            raise ValueError(f"No sequences parsed from {fasta_path}")

        window_count = write_windows(
            records=records,
            sample_id=sample_id,
            output_fasta=windows_fasta,
            output_manifest=windows_manifest,
            window_size=window_size,
            overlap=overlap,
        )
        print(f"[{sample_id}] windows: {window_count}")

        if args.window_only:
            continue

        assert model is not None and tokenizer is not None

        weighted_sum = None
        total_tokens = 0
        for record in records:
            record_mean, record_tokens = _compute_record_embedding(record, model, tokenizer, embed_settings, device)
            if weighted_sum is None:
                weighted_sum = record_mean * float(record_tokens)
            else:
                weighted_sum += record_mean * float(record_tokens)
            total_tokens += int(record_tokens)

        if weighted_sum is None or total_tokens <= 0:
            raise RuntimeError(f"No embeddings were produced for {sample_id}")

        sample_embedding = weighted_sum / float(total_tokens)
        embedded_count += 1

        per_sample_path = Path(
            per_sample_template.format(
                sample_id=sample_id,
                output_dir=str(output_dir),
                sample_dir=str(sample_dir),
                input_fasta=str(fasta_path),
            )
        )
        _save_embedding_pt(
            per_sample_path,
            sample_id=sample_id,
            layer=embed_settings.layer,
            embedding=sample_embedding,
        )
        print(f"[{sample_id}] pooled embedding: {per_sample_path}")

    if args.window_only:
        print("Completed window generation only.")
        return

    if embedded_count == 0:
        raise RuntimeError("No pooled embeddings were produced.")
    print(f"Pooled embeddings written: {embedded_count}")


if __name__ == "__main__":
    main()
