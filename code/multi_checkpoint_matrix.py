import json, os, glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

# Multi-checkpoint evaluation on VocalSet: singer-grouped 5-fold CV, official
# 15/5 singer split, singer-ID probe, and 60 random five-singer splits.
# Reuses the exact protocols of formal_matrix.py / official_split.py.

SEED = 20250911
BASE = "/root/vocalset_pilot"
MULTI = f"{BASE}/ssl_multi"

f0_df = (
    pd.read_csv(f"{BASE}/f0_features.csv")
    .drop_duplicates(subset="file_name", keep="first")
    .dropna(subset=["technique"])
    .reset_index(drop=True)
)
spec_df = (
    pd.read_csv(f"{BASE}/spectral_features.csv")
    .drop_duplicates(subset="file_name", keep="first")
    .dropna(subset=["technique"])
    .reset_index(drop=True)
)

F0_FEATS = [
    "f0_mean",
    "f0_median",
    "f0_std",
    "f0_min",
    "f0_max",
    "f0_range",
    "f0_iqr",
    "jitter_local",
    "jitter_rap",
    "vib_rate",
    "vib_extent",
    "amp_mean",
    "amp_std",
    "amp_range",
    "amp_cv",
    "tremolo_rate",
    "voicing_ratio",
    "contour_slope",
    "n_direction_changes",
    "n_frames",
    "n_voiced_frames",
]
SPEC_FEATS = [
    "duration_s",
    "loudness_db",
    "spr_db",
    "spr_mean_db",
    "hnr_proxy_db",
    "vib_rate",
    "vib_extent",
    "jitter_local",
    "band_ratio_spr_d",
    "hf_ratio",
    "flatness",
    "zcr",
    "centroid_hz",
]

merged = f0_df[["file_name", "singer_id", "technique", "gender"] + F0_FEATS].merge(
    spec_df[["file_name"] + SPEC_FEATS].rename(
        columns={c: f"spec_{c}" for c in SPEC_FEATS}
    ),
    on="file_name",
    how="inner",
)
HC_FEATS = F0_FEATS + [f"spec_{c}" for c in SPEC_FEATS]
X_hc = merged[HC_FEATS].fillna(0).values.astype(np.float64)
y = merged["technique"].values
g_singer = merged["singer_id"].values
g_tech = merged["technique"].values
fnames_all = merged["file_name"].values

SETS = [("HC34", X_hc)]

ssl_stats = pd.read_csv(f"{BASE}/ssl_stats_features.csv").drop_duplicates(
    subset="file_name", keep="first"
)
stat_cols = [c for c in ssl_stats.columns if c.startswith("stat_")]
m_ssl = merged.merge(ssl_stats[["file_name"] + stat_cols], on="file_name", how="inner")
SETS.append(
    ("SSLstats2304_w2v2base", m_ssl[stat_cols].fillna(0).values.astype(np.float64))
)

mert = pd.read_csv(f"{BASE}/mert_stats_features.csv").drop_duplicates(
    subset="file_name", keep="first"
)
mert_cols = [c for c in mert.columns if c.startswith("stat_")]
m_mert = merged.merge(mert[["file_name"] + mert_cols], on="file_name", how="inner")
SETS.append(
    ("MERTstats2304_v1-95m", m_mert[mert_cols].fillna(0).values.astype(np.float64))
)

# new checkpoints from ssl_multi/
for path in sorted(glob.glob(f"{MULTI}/*_stats_features.csv")):
    short = os.path.basename(path).replace("_stats_features.csv", "")
    df = pd.read_csv(path).drop_duplicates(subset="file_name", keep="first")
    cols = [c for c in df.columns if c.startswith("stat_")]
    m = merged.merge(df[["file_name"] + cols], on="file_name", how="inner")
    if len(m) < 2600:
        print(f"WARNING: {short} merged only {len(m)} rows", flush=True)
    SETS.append((f"{short}", m[cols].fillna(0).values.astype(np.float64)))
    print(f"loaded {short}: {len(m)} rows x {len(cols)} dims", flush=True)

results = {
    "n_files": int(len(merged)),
    "n_classes": int(len(set(y))),
    "checkpoints": [s[0] for s in SETS],
}


def grouped_folds(groups, k=5, seed=SEED):
    rng = np.random.RandomState(seed)
    unique = sorted(set(groups))
    order = rng.permutation(len(unique))
    fold_of = {unique[order[i]]: i % k for i in range(len(unique))}
    return np.array([fold_of[g] for g in groups])


def uar(y_true, y_pred):
    rec = []
    for c in set(y_true):
        mask = y_true == c
        if mask.sum() == 0:
            continue
        rec.append((y_pred[mask] == c).mean())
    return float(np.mean(rec))


def fit_predict(Xtr, ytr, Xte, clf_name, seed):
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)
    if clf_name == "logreg":
        clf = LogisticRegression(max_iter=3000, random_state=seed, C=1.0)
    elif clf_name == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(256, 128),
            max_iter=300,
            random_state=seed,
            early_stopping=False,
        )
    clf.fit(Xtr_s, ytr)
    return clf.predict(Xte_s)


print("\n=== singer-grouped 5-fold CV (all checkpoints) ===", flush=True)
fold = grouped_folds(g_singer)
for name, X in SETS:
    for clf_name in ("logreg", "mlp"):
        uars = []
        for f in range(5):
            tr, te = fold != f, fold == f
            yp = fit_predict(X[tr], y[tr], X[te], clf_name, SEED)
            uars.append(uar(y[te], yp))
        mu = float(np.mean(uars))
        results[f"cv_{name}_{clf_name}"] = {
            "mean_uar": mu,
            "folds": [float(u) for u in uars],
        }
        print(
            f"  {name:24s} {clf_name:6s} UAR={mu:.4f} folds={[round(u, 3) for u in uars]}",
            flush=True,
        )

print("\n=== official 15/5 singer split (all checkpoints, logreg+mlp) ===", flush=True)
official_train = [
    "f1",
    "f3",
    "f4",
    "f5",
    "f6",
    "f7",
    "f9",
    "m1",
    "m2",
    "m4",
    "m6",
    "m7",
    "m8",
    "m9",
    "m11",
]
tr = np.isin(g_singer, official_train)
te = ~tr
for name, X in SETS:
    for clf_name in ("logreg", "mlp"):
        yp = fit_predict(X[tr], y[tr], X[te], clf_name, SEED)
        u = uar(y[te], yp)
        results[f"official_{name}_{clf_name}"] = {"uar": u, "n_test": int(te.sum())}
        print(f"  {name:24s} {clf_name:6s} UAR={u:.4f}", flush=True)

print("\n=== singer-ID probe (technique-grouped folds, logreg) ===", flush=True)
tfold = grouped_folds(g_tech)
for name, X in SETS:
    uars = []
    for f in range(5):
        tr2, te2 = tfold != f, tfold == f
        yp = fit_predict(X[tr2], g_singer[tr2], X[te2], "logreg", SEED)
        uars.append(uar(g_singer[te2], yp))
    mu = float(np.mean(uars))
    results[f"singerid_{name}_logreg"] = {
        "mean_uar": mu,
        "folds": [float(u) for u in uars],
    }
    print(f"  {name:24s} singerID={mu:.4f}", flush=True)

print("\n=== 60 random five-singer splits: HC34 vs MERT-v1-330M ===", flush=True)
by_name = {n: X for n, X in SETS}
if "mert-v1-330m" in by_name:
    singers = sorted(set(g_singer))
    rng = np.random.RandomState(SEED)
    deltas, hc_all, mt_all = [], [], []
    for s in range(60):
        test_s = list(rng.choice(singers, size=5, replace=False))
        m_te = np.isin(g_singer, test_s)
        m_tr = ~m_te
        uh = uar(
            y[m_te],
            fit_predict(
                by_name["HC34"][m_tr], y[m_tr], by_name["HC34"][m_te], "logreg", SEED
            ),
        )
        um = uar(
            y[m_te],
            fit_predict(
                by_name["mert-v1-330m"][m_tr],
                y[m_tr],
                by_name["mert-v1-330m"][m_te],
                "logreg",
                SEED,
            ),
        )
        deltas.append(um - uh)
        hc_all.append(uh)
        mt_all.append(um)
    d = np.array(deltas)
    results["splits60_HC34_vs_mert330"] = {
        "delta_mean": float(d.mean()),
        "delta_std": float(d.std()),
        "delta_min": float(d.min()),
        "delta_max": float(d.max()),
        "frac_delta_gt_0": float((d > 0).mean()),
        "frac_delta_gt_005": float((d > 0.05).mean()),
        "hc_mean": float(np.mean(hc_all)),
        "mert_mean": float(np.mean(mt_all)),
    }
    print(
        f"  delta mean={d.mean():+.4f} sd={d.std():.4f} frac>0={(d > 0).mean():.3f}",
        flush=True,
    )

with open(f"{BASE}/multi_checkpoint_results.json", "w") as fo:
    json.dump(results, fo, indent=2)
print("\nSaved multi_checkpoint_results.json", flush=True)
