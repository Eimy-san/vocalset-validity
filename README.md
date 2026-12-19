# Measurement validity and generalizability of automated vocal-technique assessment

Code, derived data, and paper sources for:

> *Measurement validity of automated vocal-technique assessment: a
> singer-disjoint evaluation for singing pedagogy*

The study treats automated 17-class vocal-technique classification on
Annotated-VocalSet as a **measurement instrument** and asks three validity
questions under singer-disjoint conditions:

1. **Technique information** — a grid of nine frozen self-supervised
   checkpoints (seven speech-domain: wav2vec 2.0 Base, wav2vec 2.0
   Large/XLS-R-53, HuBERT Base/Large, WavLM Base/Base+/Large; two
   music-domain: MERT-v1-95M/330M) against a 34-dimensional handcrafted
   battery (HC34), an RMS-level battery variant, and an end-to-end CNN.
   The music-domain advantage over the handcrafted battery replicates at
   both MERT scales and under every protocol tested (+0.106 CV, +0.109
   official 15/5 split, +0.096–0.098 over 60/60 random five-singer splits).
2. **Singer information** — the learned representations remain highly
   singer-decodable under technique-grouped folds (MERT 0.846/0.880),
   yet high nuisance capacity did **not** preclude cross-singer
   generalization; the two properties dissociate.
3. **Error structure** — residual failure concentrates on singer-relative
   dynamic contrasts (forte/piano within a fixed sung context); a
   voicing-based account of per-class difficulty is rejected
   (Spearman rho = −0.265, p = 0.30, n = 17).
4. **Within-singer dynamics (post hoc)** — the same representations rank
   same-singer forte/piano pairs at 0.90–0.95 while singer-disjoint
   two-way detection reaches 0.64–0.83 UAR; a same-fold partner control
   contrasts same-singer against cross-singer references, and a GTSinger
   study (11 singers, 4 languages, 3,254 utterances) delimits what
   transfers across corpora.

Every pipeline decision is recorded in an append-only experiment ledger
(`data/experiments.csv`).

## Repository structure

```
vocalset-validity/
├── paper/                 # LaTeX sources and compiled PDFs
│   ├── hssc/              # current HSSC-format manuscript (sections + build script)
│   ├── figures/           # Figure1–5 and working figure sources
│   ├── main.tex/main.pdf  # earlier BRM-format manuscript, kept for provenance
│   └── supplement.tex/.pdf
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
- **GTSinger** (cross-corpus study; Zhang et al., 2024):
  https://huggingface.co/datasets/AaronZ345/GTSinger (CC BY-NC-SA 4.0)

The derived small tables (`f0_features.csv`, `spectral_features.csv`,
`data_manifest.csv`) and all result JSONs are included so that every
analysis stage (`formal_matrix.py` onward) runs without re-extraction.

**Not included** (size): the 768-d/2304-d self-supervised matrices
(`ssl_wav2vec2_features.csv`, `ssl_stats_features.csv`, `mert_stats_features.csv`)
and the GTSinger feature table. Regenerate them from the public corpora with:

```bash
python code/ssl_extract.py          # wav2vec 2.0 base, mean-pooled 768-d
python code/ssl_stats_extract.py    # wav2vec 2.0 base, statistics-pooled 2304-d
python code/mert_extract.py         # MERT-v1-95M, statistics-pooled 2304-d
python code/ssl_multi_extract.py    # full nine-checkpoint grid (speech + music)
python code/gtsinger_extract.py     # GTSinger statistics-pooled features
```

All SSL checkpoints are applied frozen, with no supervised fine-tuning.
MERT extraction was verified against the official implementation
(`code/mert_verify.py`): both checkpoints load with zero missing/unexpected/
mismatched keys, the generic `Wav2Vec2Model` forward pass matches the
official `MERTModel` hidden states bit-for-bit on test inputs, and
re-extracted statistics pooling matches the cached feature table to
float32 precision (cosine 0.99999996).

## Reproduction pipeline

| Stage | Script(s) | Output |
|---|---|---|
| Manifest & forensic audit | `build_manifest.py`, `p0_audit.py`, `audit_extended.py` | `data_manifest.csv`; 5 mislabeled `m8` scales files recovered |
| Handcrafted features (34-d) | `extract_f0_features.py`, `extract_spectral_fast.py`, `features.py` | `f0_features.csv`, `spectral_features.csv` |
| SSL features (main study) | `ssl_extract.py`, `ssl_stats_extract.py`, `mert_extract.py` | 768-d / 2304-d matrices (regenerate) |
| Nine-checkpoint grid | `ssl_multi_extract.py`, `multi_checkpoint_matrix.py` | `multi_checkpoint_results.json` (incl. 60-split summaries per MERT variant) |
| Main matrix (6 sets x 4 heads, seeds, permutation, singer-ID probe) | `formal_matrix.py` | `formal_matrix_results.json` |
| Per-class + confusion fix | `stability_fix.py` | `stability_fix_results.json` |
| Official 15/5 split + bootstrap | `official_split.py`, `stability_official.py` | superseded by `multi_checkpoint_results.json` (labeling defect, see below) |
| 60 random five-singer splits | `splits60_export.py` | `splits60_export.json` |
| End-to-end CNN (3 seeds) | `formal_cnn_train.py` | `cnn_e2e_results.json` |
| Validity probes (sex predictability) | `validity_checks.py` | `validity_check_results.json` |
| GTSinger external study | `gtsinger_labels.py`, `gtsinger_extract.py`, `gtsinger_eval.py` | `gtsinger_results.json`, `gtsinger_label_summary.json` |
| Within-singer dynamics (paired + partner control) | `dynamics_analysis.py`, `dynamics_v2.py` | `dynamics_results.json` (v1, 2,683 subset), `dynamics_results_v2.json` (full 2,687) |
| MERT verification | `mert_verify.py` | `mert_verify_report.json` |
| Paper figures | `make_figures.py`, `make_figure_checkpoints.py` | `paper/figures/*.pdf` |
| HSSC manuscript | `paper/hssc/build_hssc.py` | `paper/hssc/hssc_main.tex/.pdf` |
| Supplement | `gen_supplement.py` + `paper/supplement.tex` | `paper/supplement.pdf` |
| Submission package | `make_submission_zip.py` | flat `hssc-manuscript.zip` (LaTeX + figures) |

## Data-quality notes

1. **`sow_forte` defect.** The original Annotated-VocalSet distribution
   labels five recordings of singer m8 (scales) as `sow_forte`; edit-distance
   auditing reassigns them to `Slow_Legato_Forte`, restoring the complete
   20 x 4 x 17 factorial design of 2,688 recordings. The same `sow`→`slow`
   string mapping is applied when locating waveforms; one of the five
   carries no technique label in the released annotations and is excluded,
   leaving n = 2,687 for all analyses. `dynamics_v2.py` re-runs the
   within-singer analyses on this full manifest.
2. **`arepggios` defect.** Ten of singer f2's fast-articulated recordings
   spell `arpeggios` as `arepggios` in the release file names. The paired
   tasks are unaffected (both dynamic levels share the misspelling), but the
   partner-control match key normalizes the spelling; without
   normalization, ten fast-articulated forte takes would be unmatched
   (accuracies shift by at most 0.4 points with unchanged conclusions).
3. **`official_split_results.json` (removed).** This historical file
   mislabeled its `official_MERTstats2304_logreg` entry (the value actually
   belongs to wav2vec 2.0 statistics). The authoritative official-split and
   60-split numbers are in `multi_checkpoint_results.json`; the defective
   file was therefore removed from the repository.
4. **`stability_results.json` provenance.** Its `confusion_pairs_MERT` key
   actually contains **SSLstats2304** confusions because of a labeling error
   in the run that produced it. The authoritative MERT confusion tables are
   in `data/results/stability_fix_results.json`
   (`confusion_pairs_MERT`, `pooled_cv_perclass_MERT`); the main text uses
   only the corrected file (see the AUDIT row in `data/experiments.csv`).

## License

Code and paper sources: to be chosen by the authors before release.
Corpus data remain under the licenses of the original deposits
(VocalSet/Annotated-VocalSet: Zenodo; GTSinger: CC BY-NC-SA 4.0).
