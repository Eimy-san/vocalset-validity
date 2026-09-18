import json
import numpy as np

fm = json.load(open("formal_matrix_results.json"))
sf = json.load(open("stability_fix_results.json"))
sr = json.load(open("stability_results.json"))
cn = json.load(open("cnn_e2e_results.json"))
sp = json.load(open("splits60_export.json"))
vc = json.load(open("validity_check_results.json"))

def f3(x):
    return f"{x:.3f}"

sets_order = [
    ("HC34", "Handcrafted (34-d)"),
    ("SSLmean768", "wav2vec 2.0 mean (768-d)"),
    ("SSLstats2304", "wav2vec 2.0 stats (2304-d)"),
    ("MERTstats2304", "MERT stats (2304-d)"),
    ("HC+SSLstats", "HC + wav2vec stats"),
    ("HC+MERT", "HC + MERT stats"),
]
heads = ["logreg", "svm", "rf", "mlp"]
head_names = {"logreg": "LogReg", "svm": "SVM", "rf": "RF", "mlp": "MLP"}

rows = []
for key, label in sets_order:
    cells = []
    for h in heads:
        k = f"tech_{key}_{h}"
        cells.append(f3(fm[k]["mean_uar"]) if k in fm else "---")
    rows.append(f"{label} & " + " & ".join(cells) + r" \\")
table_s1 = "\n".join(rows)

sid_rows = []
for key, label in sets_order[:4]:
    cells = []
    for h in ["logreg", "mlp", "rf"]:
        k = f"singerid_{key}_{h}"
        cells.append(f3(fm[k]["mean_uar"]) if k in fm else "---")
    sid_rows.append(f"{label} & " + " & ".join(cells) + r" \\")
table_s2 = "\n".join(sid_rows)

s_hc = fm["seeds_HC34_logreg"]["seed_uars"]
s_me = fm["seeds_MERTstats2304_mlp"]["seed_uars"]
cnn_rows = []
cnn_means = []
for seed, res in cn["results"].items():
    fu = np.array(res["fold_uars"])
    cnn_means.append(fu.mean())
    cnn_rows.append(
        f"CNN (seed {seed.split('_')[1]}) & "
        + " & ".join(f3(x) for x in fu)
        + f" & {f3(fu.mean())} & {fu.std():.3f} \\\\"
    )
table_s3_rows = [
    r"HC34 + LogReg & " + " & ".join(f3(x) for x in s_hc)
    + f" & {np.mean(s_hc):.3f} & {np.std(s_hc):.3f} \\\\",
    r"MERT stats + MLP & " + " & ".join(f3(x) for x in s_me)
    + f" & {np.mean(s_me):.3f} & {np.std(s_me):.3f} \\\\",
]
table_s3 = "\n".join(table_s3_rows)
table_scnn = "\n".join(cnn_rows)

split_rows = []
for i, (singers, h, m) in enumerate(
    zip(sp["test_singers"], sp["hc_uars"], sp["mert_uars"]), 1
):
    split_rows.append(
        f"{i} & {', '.join(singers)} & {h:.3f} & {m:.3f} & {m - h:+.3f} \\\\"
    )
table_s4 = "\n".join(split_rows)

hc_pc = sr["pooled_cv_perclass"]["HC34"]["per_class"]
me_pc = sf["pooled_cv_perclass_MERT"]["per_class"]
conf_hc = fm.get("confusion_pairs_HC", [])
conf_me = sf.get("confusion_pairs_MERT", [])
conf_rows = []
for cls in sorted(conf_hc.keys(), key=lambda c: conf_hc[c]["count"], reverse=True):
    a = conf_hc[cls]
    b = conf_me[cls]
    pa = f"{cls} $\\to$ {a['top_confused_with']}" if a["top_confused_with"] else "---"
    pb = f"{cls} $\\to$ {b['top_confused_with']}" if b["top_confused_with"] else "---"
    conf_rows.append(f"{pa} & {a['count']} & {pb} & {b['count']} \\\\")
table_s5 = "\n".join(conf_rows)
table_s5 = table_s5.replace("_", r"\_")

feat_rows = [
    ("f0\\_mean, f0\\_median", "central F0 level (Hz)"),
    ("f0\\_std, f0\\_range, f0\\_iqr", "F0 dispersion"),
    ("f0\\_min, f0\\_max", "F0 extremes"),
    ("jitter\\_local, jitter\\_rap", "cycle-to-cycle F0 perturbation"),
    ("vib\\_rate, vib\\_extent", "vibrato rate (Hz) and extent (semitones)"),
    ("amp\\_mean, amp\\_std, amp\\_range, amp\\_cv", "amplitude level, dispersion, dynamics"),
    ("tremolo\\_rate", "amplitude oscillation rate"),
    ("voicing\\_ratio, n\\_frames, n\\_voiced\\_frames", "phonation proportion and frame counts"),
    ("contour\\_slope, n\\_direction\\_changes", "pitch-contour shape and control"),
    ("duration\\_s", "recording duration"),
    ("loudness\\_db", "absolute loudness estimate"),
    ("spr\\_db, spr\\_mean\\_db", "spectral peak-to-rest ratio (spot and mean)"),
    ("hnr\\_proxy\\_db", "harmonics-to-noise proxy"),
    ("band\\_ratio\\_spr\\_d", "energy concentration around spectral peak"),
    ("hf\\_ratio", "high-frequency energy ratio"),
    ("flatness", "spectral flatness"),
    ("zcr", "zero-crossing rate"),
    ("centroid\\_hz", "spectral centroid"),
    ("spec\\_vib\\_rate, spec\\_vib\\_extent", "spectral-domain vibrato estimates"),
    ("spec\\_jitter\\_local", "spectral-domain jitter estimate"),
]
table_s6 = "\n".join(f"{a} & {b} \\\\" for a, b in feat_rows)

# per-class exact-interval table (moved from main text)
hc_pc = sr["pooled_cv_perclass"]["HC34"]["per_class"]
me_pc = sf["pooled_cv_perclass_MERT"]["per_class"]
rows_pc = []
for c in sorted(hc_pc.keys()):
    h, m = hc_pc[c], me_pc[c]
    ce = c.replace("_", "\\_")
    rows_pc.append(
        f"{ce} ({h['n']}) & {h['recall']:.3f} [{h['ci_lo']:.3f}, {h['ci_hi']:.3f}] & "
        f"{m['recall']:.3f} [{m['ci_lo']:.3f}, {m['ci_hi']:.3f}] \\\\"
    )
table_perc = "\n".join(rows_pc)

gp = vc["gender_predictability"]
tex = r"""\documentclass[12pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{times}
\usepackage{booktabs}
\usepackage{caption}
\usepackage{longtable}
\usepackage{float}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small,labelfont=bf}
\linespread{1.05}
\renewcommand{\thetable}{S\arabic{table}}
\newcommand{\uar}{\textsc{uar}}
\newcommand{\feat}{\textsc{hc34}}
\newcommand{\mert}{\textsc{mert}}
\newcommand{\wv}{\textsc{wav2vec}}

\begin{document}

\title{Supplementary Material for\\
``Measurement validity and generalizability of automated vocal-technique
assessment: a singer-disjoint evaluation of handcrafted and self-supervised
acoustic features''}
\author{}
\date{}
\maketitle

\section{S1. Full feature--head matrix}

Table~\ref{tab:s1} reports the complete technique-classification matrix under
singer-grouped five-fold cross-validation, including the linear SVM that was
run only for the low-dimensional handcrafted set (heads were selected before
seeing results; no hyperparameter search was performed on held-out singers).
All values are unweighted average recall over the 17 technique classes,
averaged over the five folds.

\begin{table}[H]
\centering
\caption{Technique classification, \uar{}, singer-grouped 5-fold CV ($n=2{,}687$).}
\label{tab:s1}
\begin{tabular}{lcccc}
\toprule
Feature set & LogReg & SVM & RF & MLP \\
\midrule
__TABLE_S1__
\bottomrule
\end{tabular}
\end{table}

\section{S2. Singer-identity decoding}

Identity was decoded with folds grouped by \emph{technique}: each fold holds
out all recordings of one or more technique categories, so identity is
predicted on recordings of held-out technique contexts and cannot borrow from
same-technique recordings of the same singer. Table~\ref{tab:s2} reports all
heads that were run for this probe. The corresponding technique-classification
values for the same feature sets under singer-grouped cross-validation appear
in Table~S1 (LogReg/MLP columns); the main-text figure pairs the two axes
directly.

\begin{table}[H]
\centering
\caption{Singer-identity decoding, \uar{} over 20 singers, technique-grouped 5-fold CV.}
\label{tab:s2}
\begin{tabular}{lccc}
\toprule
Feature set & LogReg & RF & MLP \\
\midrule
__TABLE_S2__
\bottomrule
\end{tabular}
\end{table}

A sex-predictability probe (logistic regression on the handcrafted battery,
singer-grouped folds) reached __GP__, confirming that voice-type information
is abundant in these acoustic summaries; because the factorial design gives
every singer every technique, sex is marginally independent of the technique
labels and cannot by itself produce class-discriminative shortcuts.

\section{S3. Per-class recall with exact intervals}

Table~\ref{tab:sperc} lists pooled per-class recall with exact
Clopper--Pearson 95\% intervals for the two strongest feature sets
(logistic-regression head, pooled across singer-grouped cross-validation
folds). These values back the main-text Figure~3 dumbbell plot.

\begin{table}[H]
\centering
\caption{Pooled per-class recall with exact 95\% Clopper--Pearson intervals (\uar{}, logistic-regression head, singer-grouped CV).}
\label{tab:sperc}
\setlength{\tabcolsep}{4.5pt}
\small
\begin{tabular}{lrl}
\toprule
Class & \feat{} recall [CI] & \mert{} recall [CI] \\
\midrule
__TABLE_SPERC__
\bottomrule
\end{tabular}
\end{table}

\section{S4. Seed stability}

Table~\ref{tab:s4} lists per-seed cross-validation \uar{} values for two
representative feature--head pairs (columns are five random seeds).
Table~\ref{tab:scnn} reports the CNN separately: each row is one of three
training seeds, and its columns are the five singer-disjoint cross-validation
folds within that training seed, with the across-fold mean and standard
deviation. All standard deviations are population SDs (NumPy default),
matching the convention used throughout the paper.

\begin{table}[H]
\centering
\caption{Seed stability of \feat{} + LogReg and \mert{} stats + MLP. Columns are five random seeds; ``mean'' and ``SD'' summarize across seeds.}
\label{tab:s4}
\setlength{\tabcolsep}{4pt}
\small
\begin{tabular}{lccccccc}
\toprule
Run & Seed 1 & Seed 2 & Seed 3 & Seed 4 & Seed 5 & mean & SD \\
\midrule
__TABLE_S3__
\bottomrule
\end{tabular}
\end{table}

\begin{table}[H]
\centering
\caption{Fold-level CNN results. Each row is one training seed; columns are the five singer-disjoint CV folds within that seed, with across-fold mean and SD.}
\label{tab:scnn}
\setlength{\tabcolsep}{4pt}
\small
\begin{tabular}{lccccccc}
\toprule
Training seed & Fold 1 & Fold 2 & Fold 3 & Fold 4 & Fold 5 & mean & SD \\
\midrule
__TABLE_SCNN__
\bottomrule
\end{tabular}
\end{table}

\section{S5. The 60 random five-singer splits}

Table~\ref{tab:s6} lists, for each of the 60 random five-singer test splits,
the held-out singers and the per-split \uar{} of \feat{} and \mert{}
statistics (logistic-regression head). Splits were drawn once with a fixed
seed and reused for both feature sets, so the comparison is paired.

\begin{longtable}{rllcc}
\caption{Per-split results for the 60 random five-singer test splits.}
\label{tab:s6}\\
\toprule
\# & Held-out singers & \feat{} & \mert{} & $\Delta$ \\
\midrule
\endfirsthead
\toprule
\# & Held-out singers & \feat{} & \mert{} & $\Delta$ \\
\midrule
\endhead
__TABLE_S4__
\midrule
\multicolumn{5}{c}{Mean $\pm$ SD: __HC_M__ $\pm$ __HC_S__ \quad __ME_M__ $\pm$ __ME_S__ \quad $\Delta$ __DM__ $\pm$ __DS__}\\
\bottomrule
\end{longtable}

\section{S6. Confusion pairs}

Table~\ref{tab:s7} lists the largest true-class $\to$ predicted-class
confusion masses for both representations (pooled CV folds, logistic-regression
head), sorted by \feat{} frequency.

\begin{table}[H]
\centering
\caption{Largest confusion pairs. Counts are recordings; denominators are class sizes.}
\label{tab:s7}
\small
\begin{tabular}{lr lr}
\toprule
\multicolumn{2}{c}{\feat{}} & \multicolumn{2}{c}{\mert{} stats} \\
\cmidrule(lr){1-2}\cmidrule(lr){3-4}
Pair & $n$ & Pair & $n$ \\
\midrule
__TABLE_S5__
\bottomrule
\end{tabular}
\end{table}

\section{S7. Feature definitions}

Table~\ref{tab:s8} summarizes the 34 handcrafted measurements. F0- and
amplitude-based quantities (21) were derived from the released per-frame
annotation tracks; spectral quantities (13) were computed from the audio.
Quantities computed in both domains carry a \texttt{spec\_} prefix in the
spectral version.

\begin{table}[H]
\centering
\caption{Handcrafted feature battery (\feat{}, 34 dimensions).}
\label{tab:s8}
\small
\begin{tabular}{ll}
\toprule
Features & Interpretation \\
\midrule
__TABLE_S6__
\bottomrule
\end{tabular}
\end{table}

\section{S8. Implementation details}

Feature extraction and classification used Python with \texttt{scikit-learn};
self-supervised features were extracted with PyTorch (2.6.0, CUDA 12.4) using
the self-supervised wav2vec~2.0 Base checkpoint (\texttt{facebook/wav2vec2-base},
pre-training only, no supervised fine-tuning; 16~kHz)
and MERT-v1-95M (24~kHz), both applied frozen; final-layer states were pooled
by mean (768-d) or by concatenating mean, standard deviation, and maximum per
dimension (2304-d). The CNN used 128-band log-mel spectrograms (50--8000~Hz,
400 frames, dB-scaled with peak normalization), a four-block convolutional
stack (32--64--128--256 channels, batch normalization), a linear classifier,
class-weighted cross-entropy (weights capped at 3), Adam (learning rate
$10^{-3}$, batch 32, 50 epochs), and the same singer-disjoint folds as all
other models. The permutation test used 200 label permutations through the
identical fold pipeline (real \uar{} __REAL__, permutation maximum __PMAX__,
Monte Carlo $p = 1/201 = 0.005$; no permuted
statistic exceeded the observed value). Bootstrap intervals on the official split used 1{,}000
resamples of test recordings. The audit chain (file naming, joins, relabeling,
ledger) is described in the main text; the analysis manifest contains 2{,}688
recordings, of which 2{,}687 entered all analyses: one recording (singer m8,
scales context, Slow\_Legato\_Forte) produced no valid MERT embedding at
extraction and was lost in the inner join of feature tables.

\end{document}
"""

tex = tex.replace("__TABLE_S1__", table_s1)
tex = tex.replace("__TABLE_S2__", table_s2)
tex = tex.replace("__TABLE_S3__", table_s3)
tex = tex.replace("__TABLE_SCNN__", table_scnn)
tex = tex.replace("__TABLE_SPERC__", table_perc)
tex = tex.replace("__TABLE_S4__", table_s4)
tex = tex.replace("__TABLE_S5__", table_s5)
tex = tex.replace("__TABLE_S6__", table_s6)
tex = tex.replace("__GP__", f3(gp))
tex = tex.replace("__HC_M__", f"{np.mean(sp['hc_uars']):.3f}")
tex = tex.replace("__HC_S__", f"{np.std(sp['hc_uars']):.3f}")
tex = tex.replace("__ME_M__", f"{np.mean(sp['mert_uars']):.3f}")
tex = tex.replace("__ME_S__", f"{np.std(sp['mert_uars']):.3f}")
tex = tex.replace("__DM__", f"+{np.mean(sp['mert_uars'] - np.array(sp['hc_uars'])):.3f}")
tex = tex.replace("__DS__", f"{np.std(sp['mert_uars'] - np.array(sp['hc_uars'])):.3f}")
tex = tex.replace("__REAL__", f3(fm["permutation_HC34"]["real_uar"]))
tex = tex.replace("__PMAX__", f3(fm["permutation_HC34"]["perm_max"]))

open("supplement.tex", "w").write(tex)
print("supplement.tex written,", len(tex.splitlines()), "lines")
