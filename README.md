# Evo2 Host Prediction

This repository reproduces the core host-retrieval analyses from the manuscript:

**Bacteriophage Host Prediction Using a Genome Language Model**  
Zhijie Wang, Javier Arsuaga (February 12, 2026)

## What This Repository Reproduces

The study frames phage-host prediction as an unsupervised retrieval problem:

- Embed phage and host genomes with frozen `Evo2-7B`.
- Rank candidate hosts by cosine similarity in normalized embedding space.
- Compare against unsupervised baselines (`BLASTN`, `VirHostMatcher`, `PHIST`, `WIsH`).
- Fuse rankings with reciprocal rank fusion (RRF) without supervised label training.

The released bundle includes precomputed score matrices and metadata needed to reproduce the reported ranking metrics and fusion results.

## Study Design (As Implemented Here)

- **Data source:** Virus-Host DB (October 2024 release 219; processed subsets used in manuscript).
- **Development cohort (Gram-positive):** 3,538 interactions, 3,514 unique phages, 209 host species.
- **Held-out test cohort (Gram-negative):** 4,600 interactions, 4,490 unique phages, 308 host species.
- **Evaluation:** host-balanced `MRR`, `Hit@1`, `Hit@5`, `Hit@10`.
- **Normalization reference:** disjoint external phage bank of 1,500 phages (`data/taxids/virusbank1500_phage_taxids.csv`).
- **Evo2 setting used for released matrices:** block 24 embeddings with phage-bank-only normalization (`phage_host_score_evo2_virusbankonly.csv`).
- **Fusion setting used in manuscript:** `BLASTN + VirHostMatcher + PHIST + Evo2` via RRF (`k=60`).

## Requirements

- Python 3.10+.
- Install core dependencies:

```bash
pip install -r requirements.txt
```

- For embedding generation with Evo2 (`code/embed_fasta_pipeline.py`), install Evo2 from:
  - https://github.com/ArcInstitute/evo2

## Repository Layout

- `data/taxids`
  - `gram_neg_phage_host_pairs.csv`
  - `gram_pos_phage_host_pairs.csv`
  - `virusbank1500_phage_taxids.csv`
- `data/matrices/gram_neg` and `data/matrices/gram_pos`
  - `phage_host_score_blastn.csv`
  - `phage_host_score_phist.csv`
  - `phage_host_score_virhostmatcher.csv`
  - `phage_host_score_wish.csv`
  - `phage_host_score_evo2_virusbankonly.csv`
  - All matrices are phage x host (`phage_id` row IDs, host TaxID columns).
- `data/stratification/gram_neg`
  - phage length and host MGE coverage metadata used in stratified analyses.
- `code`
  - metric computation, cosine scoring, rank fusion, and Evo2 embedding pipeline.
  - See `code/README.md` for script-level usage details.

## Quick Start (Reproduce Main Numbers from Precomputed Matrices)

Run from repository root.

1. Compute metrics for one matrix (example: Evo2 on held-out Gram-negative cohort):

```bash
python code/compute_metrics.py \
  --matrix data/matrices/gram_neg/phage_host_score_evo2_virusbankonly.csv \
  --mapping data/taxids/gram_neg_phage_host_pairs.csv
```

2. Evaluate the manuscript-selected 4-way RRF fusion:

```bash
python code/evaluate_rank_fusion_overall.py \
  --matrix blastn=data/matrices/gram_neg/phage_host_score_blastn.csv \
  --matrix vhm=data/matrices/gram_neg/phage_host_score_virhostmatcher.csv \
  --matrix phist=data/matrices/gram_neg/phage_host_score_phist.csv \
  --matrix evo2=data/matrices/gram_neg/phage_host_score_evo2_virusbankonly.csv \
  --mapping data/taxids/gram_neg_phage_host_pairs.csv \
  --sizes 4
```

## Headline Reproduced Results (Held-Out Gram-Negative Cohort)

Host-balanced metrics from the bundled score matrices:

| Model | MRR | Hit@1 | Hit@5 | Hit@10 |
|---|---:|---:|---:|---:|
| BLASTN | 0.3030 | 0.2221 | 0.3802 | 0.4602 |
| VirHostMatcher | 0.3207 | 0.2315 | 0.3902 | 0.4929 |
| PHIST | 0.2676 | 0.2209 | 0.3083 | 0.3381 |
| WIsH | 0.2476 | 0.1692 | 0.3020 | 0.4246 |
| Evo2 | 0.3106 | 0.1939 | 0.4368 | 0.5541 |
| 4-way RRF (BLASTN+VirHostMatcher+PHIST+Evo2) | 0.3681 | 0.2688 | 0.4689 | 0.5847 |

These reproduce the manuscript’s key takeaway: Evo2 is strongest as a high-recall candidate generator, and label-free rank fusion improves overall ranking quality.

## Optional: Run on Your Own FASTA/Embeddings

- Generate embeddings: `code/embed_fasta_pipeline.py` (example config: `code/embed_config.example.json`)
- Build cosine matrix: `code/compute_cosine_similarity.py`
- Compute host-balanced metrics: `code/compute_metrics.py`
- Evaluate fusion combinations: `code/evaluate_rank_fusion_overall.py`

## Scope and Limitations

This repository reproduces a closed-world species-level retrieval benchmark over fixed host candidate sets. Scores are ranking signals (not calibrated probabilities), and predictions are hypothesis-generating; experimental validation is required for downstream biological or clinical decisions.

## License

This project is released under the Apache License 2.0. See `LICENSE`.

## Citation

If you use this repository, please cite:

```bibtex
@misc{wang2026bacteriophage_host_prediction,
  title = {Bacteriophage Host Prediction Using a Genome Language Model},
  author = {Wang, Zhijie and Arsuaga, Javier},
  year = {2026},
  month = feb,
  note = {Preprint},
  url = {https://github.com/Arsuaga-Vazquez-Lab/Evo2-Host-Prediction}
}
```
