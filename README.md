# Open-Source Reproducibility Bundle

This directory contains the data tables and scripts needed to reproduce the manuscript host-phage ranking analyses.

## Requirements

- Python 3.10+.
- Install core dependencies:
  ```bash
  pip install -r requirements.txt
  ```
- For Evo2 embedding generation (`code/embed_fasta_pipeline.py`), install Evo2 from the official repository:
  - https://github.com/ArcInstitute/evo2
  - Follow Evo2 setup instructions there (this bundle does not pin `torch` separately).

## What is included

- Curated taxid sets for the evaluation cohorts and external virus bank.
- Precomputed phage-host score matrices for all five methods on Gram-negative and Gram-positive cohorts.
- Gram-negative stratification metadata (virus length, VIBRANT MGE coverage, ISEScan insertion-sequence coverage).
- Standalone scripts for z-score + L2 normalization, cosine scoring, host-balanced evaluation, and rank fusion.

## Directory layout

- `data/taxids`
  - `gram_neg_phage_host_pairs.csv`: canonical Gram-negative links (`phage_id`, `host_id`), 4490 phages x 308 hosts.
  - `gram_pos_phage_host_pairs.csv`: canonical Gram-positive links (`phage_id`, `host_id`), 3514 phages x 209 hosts.
  - `virusbank1500_phage_taxids.csv`: disjoint phage bank (`phage_id`, `gram`), 1500 phages.
- `data/matrices/gram_neg`
- `data/matrices/gram_pos`
  - `phage_host_score_blastn.csv`
  - `phage_host_score_phist.csv`
  - `phage_host_score_virhostmatcher.csv`
  - `phage_host_score_wish.csv`
  - `phage_host_score_evo2_virusbankonly.csv`
  - Matrix orientation is always phage x host (`phage_id` rows, host-taxid columns).
- `data/stratification/gram_neg`
  - `gram_neg_phage_length_nt.csv`
  - `gram_neg_host_vibrant_mge_nucl_coverage_pct.csv`
  - `gram_neg_host_isescan_insertion_sequence_nucl_coverage_pct.csv`
  - `gram_neg_missing_isescan_host_taxids.csv`
- `code`
  - See `code/README.md` for script-by-script usage.

## Quick start (precomputed matrices)

Run from repository root.

1. Compute host-balanced metrics for a single matrix.
```bash
python code/compute_metrics.py \
  --matrix data/matrices/gram_neg/phage_host_score_evo2_virusbankonly.csv \
  --mapping data/taxids/gram_neg_phage_host_pairs.csv
```

2. Evaluate rank fusion combinations.
```bash
python code/evaluate_rank_fusion_overall.py \
  --matrix blastn=data/matrices/gram_neg/phage_host_score_blastn.csv \
  --matrix vhm=data/matrices/gram_neg/phage_host_score_virhostmatcher.csv \
  --matrix phist=data/matrices/gram_neg/phage_host_score_phist.csv \
  --matrix evo2=data/matrices/gram_neg/phage_host_score_evo2_virusbankonly.csv \
  --mapping data/taxids/gram_neg_phage_host_pairs.csv \
  --sizes 4
```

## Optional: run from your own embeddings

If you have Evo2 installed and your own FASTA files/embeddings, use:

- `code/embed_fasta_pipeline.py` to write embedding `.pt` files.
- `code/compute_cosine_similarity.py` to produce phage-host score matrices.
- `code/compute_metrics.py` for host-balanced MRR/Hit@K.
