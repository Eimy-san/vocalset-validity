# Measurement validity and generalizability of automated vocal-technique assessment

Code, derived data, and paper sources for:

> *Measurement validity and generalizability of automated vocal-technique
> assessment: a singer-disjoint evaluation of handcrafted and self-supervised
> acoustic features*

The study treats automated 17-class vocal-technique classification on
Annotated-VocalSet as a **measurement instrument** and asks three validity
questions under singer-disjoint conditions:

1. **Technique information** — handcrafted acoustics (HC34) vs. frozen
   speech-domain SSL (wav2vec 2.0 Base) vs. music-domain SSL (MERT-v1-95M)
   vs. end-to-end CNN: MERT statistics lead under every protocol tested
   (0.714 CV / 0.720 official split / 60/60 random five-singer splits).
2. **Singer information** — the learned representations remain highly
   singer-decodable under technique-grouped folds (MERT 0.846), yet high
   nuisance capacity did **not** preclude cross-singer generalization.
3. **Error structure** — residual failure concentrates on singer-relative
   dynamic contrasts (forte/piano within a fixed sung context); a
   voicing-based account of per-class difficulty is rejected
   (Spearman rho = -0.27, p = 0.30).

Every pipeline decision is recorded in an append-only experiment ledger
(`data/experiments.csv`).

## Repository structure

```
vocalset-validity/
├── paper/                 # LaTeX sources, refs.bib, compiled PDFs, figures
├── code/                  # extraction, audit, modeling, figures, supplement
├── data/
│   ├── data_manifest.csv  # 2,688-recording file-level manifest
│   ├── f0_features.csv    # 21 F0/amplitude measurements per recording
│   ├── spectral_features.csv  # 13 spectral measurements per recording
│   ├── results/           # all result JSONs backing every number in the paper
│   └── experiments.csv    # append-only experiment ledger
└── requirements.txt
```

## Requirements

- Python >= 3.10
- `torch==2.6.0` (CUDA 12.4 used for the original runs; CPU works for the
  scikit-learn stages)
- `transformers`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `soundfile`,
  `matplotlib`

```bash
pip install -r requirements.txt
```

## Data availability

- **VocalSet** (audio; Wilkins et al., 2018): https://doi.org/10.5281/zenodo.1442513
- **Annotated-VocalSet** (frame-level F0/amplitude annotations; Faghih &
  Timoney, 2022): https://doi.org/10.5281/zenodo.7061507

The derived small tables (`f0_features.csv`, `spectral_features.csv`,
`data_manifest.csv`) and all result JSONs are included so that every
analysis stage (`formal_matrix.py` onward) runs without re-extraction.

**Not included** (size): the 768-d/2304-d self-supervised matrices
(`ssl_wav2vec2_features.csv`, `ssl_stats_features.csv`, `mert_stats_features.csv`).
Regenerate them from the public corpora with:

```bash
python code/ssl_extract.py          # wav2vec 2.0 base, mean-pooled 768-d
python code/ssl_stats_extract.py    # wav2vec 2.0 base, statistics-pooled 2304-d
python code/mert_extract.py         # MERT-v1-95M, statistics-pooled 2304-d
```

Both SSL checkpoints are applied frozen, with no supervised fine-tuning
(`facebook/wav2vec2-base`, pre-training only; `m-a-p/MERT-v1-95M`).

## Reproduction pipeline

| Stage | Script(s) | Output |
|---|---|---|
| Manifest & forensic audit | `build_manifest.py`, `p0_audit.py`, `audit_extended.py` | `data_manifest.csv`; 5 mislabeled `m8` scales files recovered |
| Handcrafted features (34-d) | `extract_f0_features.py`, `extract_spectral_fast.py`, `features.py` | `f0_features.csv`, `spectral_features.csv` |
| SSL features | `ssl_extract.py`, `ssl_stats_extract.py`, `mert_extract.py` | 768-d / 2304-d matrices (regenerate) |
| Main matrix (6 sets x 4 heads, seeds, permutation, singer-ID probe) | `formal_matrix.py` | `formal_matrix_results.json` |
| Per-class + confusion fix | `stability_fix.py` | `stability_fix_results.json` |
| Official 15/5 split + bootstrap | `official_split.py`, `stability_official.py` | `official_split_results.json` |
| 60 random five-singer splits | `splits60_export.py` | `splits60_export.json` |
| End-to-end CNN (3 seeds) | `formal_cnn_train.py` | `cnn_e2e_results.json` |
| Validity probes (sex predictability) | `validity_checks.py` | `validity_check_results.json` |
| Paper figures | `make_figures.py` | `paper/figures/*.pdf` |
| Supplement | `gen_supplement.py` | `supplement.tex` |

Manuscript: `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`.

## Data-quality note

`data/results/stability_results.json` is a historical artifact kept for
provenance: its `confusion_pairs_MERT` key actually contains **SSLstats2304**
confusions because of a labeling error in the run that produced it. The
authoritative MERT confusion tables are in
`data/results/stability_fix_results.json` (`confusion_pairs_MERT`,
`pooled_cv_perclass_MERT`). The main text uses only the corrected file; see
the AUDIT row in `data/experiments.csv`.

## Known data fix

The original Annotated-VocalSet distribution labels five recordings of
singer m8 (scales) as `sow_forte`; edit-distance auditing reassigns them to
`Slow_Legato_Forte`, restoring the complete 20 x 4 x 17 factorial design of
2,688 recordings. One recording (`m8_scales_f_slow_forte_o`) produced no
valid MERT embedding at extraction and was lost in the feature-table inner
join, leaving n = 2,687 for all analyses.

## License

Code and paper sources: to be chosen by the authors before release.
Corpus data remain under the licenses of the original Zenodo deposits.
