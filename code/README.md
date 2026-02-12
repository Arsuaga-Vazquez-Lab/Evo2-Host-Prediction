# Code Usage Guide

All commands below assume your current directory is this `code` folder.

## Prerequisites

- Python 3.10+.
- Core dependencies for scoring/evaluation scripts:
  ```bash
  pip install -r ../requirements.txt
  ```
- For Evo2 embedding generation only (`embed_fasta_pipeline.py`):
  - Install Evo2 from https://github.com/ArcInstitute/evo2

## 1) Embed genomes from FASTA (Evo2)

Script: `embed_fasta_pipeline.py`

Input:
- JSON config with FASTA input directory and output directory.
- Example config in this repo: `embed_config.example.json`.

Output:
- Per-sample pooled embeddings as `.pt` files.

Example:
```bash
python embed_fasta_pipeline.py \
  --config ./embed_config.example.json
```

## 2) Compute cosine score matrix

Script: `compute_cosine_similarity.py`

Input:
- Host embeddings (`.pt`, file or directory of `.pt` files).
- Phage embeddings (`.pt`, file or directory of `.pt` files).
- Optional bank embeddings for `hosts_plus_bank` or `bank_only`.

Output:
- Phage x host score matrix CSV (`phage_id` rows, host-taxid columns).

Example:
```bash
python compute_cosine_similarity.py \
  --host-embeddings /path/to/host_embeddings.pt \
  --phage-embeddings /path/to/phage_embeddings.pt \
  --reference-mode bank_only \
  --bank-embeddings /path/to/bank_embeddings.pt \
  --output /tmp/example_scores.csv
```

## 3) Compute host-balanced metrics (MRR, Hit@K)

Script: `compute_metrics.py`

Input:
- Score matrix CSV (phage x host by default).
- Mapping CSV with `phage_id` and `host_id`.
- Optional `--gram-status` filter if your mapping CSV has a `gram_status` column.

Output:
- JSON printed to stdout (and optional `--output-json` file).

Example:
```bash
python compute_metrics.py \
  --matrix ../data/matrices/gram_neg/phage_host_score_evo2_virusbankonly.csv \
  --mapping ../data/taxids/gram_neg_phage_host_pairs.csv
```

Note:
- `host_balanced_metrics.py` is a thin alias to the same CLI.
- The bundled `data/taxids/gram_neg_phage_host_pairs.csv` and `data/taxids/gram_pos_phage_host_pairs.csv`
  are already gram-specific and do not require `--gram-status`.

## 4) Evaluate rank fusion combinations

Script: `evaluate_rank_fusion_overall.py`

Input:
- Multiple score matrices via repeated `--matrix LABEL=PATH`.
- Mapping CSV.

Output:
- Fusion metrics table (stdout) or CSV (`--output`).

Example:
```bash
python evaluate_rank_fusion_overall.py \
  --matrix blastn=../data/matrices/gram_neg/phage_host_score_blastn.csv \
  --matrix vhm=../data/matrices/gram_neg/phage_host_score_virhostmatcher.csv \
  --matrix phist=../data/matrices/gram_neg/phage_host_score_phist.csv \
  --matrix evo2=../data/matrices/gram_neg/phage_host_score_evo2_virusbankonly.csv \
  --mapping ../data/taxids/gram_neg_phage_host_pairs.csv \
  --sizes 4
```

## 5) Normalization helpers (library)

Module: `whiten_utils.py`

Provides:
- Reference-set z-score statistics.
- z-score then L2 normalization.
- Cosine similarity matrix helper.
