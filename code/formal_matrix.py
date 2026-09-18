import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

SEED = 20250911
BASE = "/root/vocalset_pilot"

f0_df = pd.read_csv(f"{BASE}/f0_features.csv").drop_duplicates(subset="file_name", keep="first").dropna(subset=["technique"]).reset_index(drop=True)
spec_df = pd.read_csv(f"{BASE}/spectral_features.csv").drop_duplicates(subset="file_name", keep="first").dropna(subset=["technique"]).reset_index(drop=True)
ssl_stats = pd.read_csv(f"{BASE}/ssl_stats_features.csv").drop_duplicates(subset="file_name", keep="first")
ssl_mean = pd.read_csv(f"{BASE}/ssl_wav2vec2_features.csv").drop_duplicates(subset="file_name", keep="first")
mert = pd.read_csv(f"{BASE}/mert_stats_features.csv").drop_duplicates(subset="file_name", keep="first")

F0_FEATS = ["f0_mean", "f0_median", "f0_std", "f0_min", "f0_max", "f0_range",
            "f0_iqr", "jitter_local", "jitter_rap", "vib_rate", "vib_extent",
            "amp_mean", "amp_std", "amp_range", "amp_cv", "tremolo_rate",
            "voicing_ratio", "contour_slope", "n_direction_changes", "n_frames",
            "n_voiced_frames"]
SPEC_FEATS = ["duration_s", "loudness_db", "spr_db", "spr_mean_db", "hnr_proxy_db",
              "vib_rate", "vib_extent", "jitter_local", "band_ratio_spr_d",
              "hf_ratio", "flatness", "zcr", "centroid_hz"]

merged = f0_df[["file_name", "singer_id", "technique", "gender"] + F0_FEATS].merge(
    spec_df[["file_name"] + SPEC_FEATS].rename(columns={c: f"spec_{c}" for c in SPEC_FEATS}),
    on="file_name", how="inner")
HC_FEATS = F0_FEATS + [f"spec_{c}" for c in SPEC_FEATS]

stat_cols = [c for c in ssl_stats.columns if c.startswith("stat_")]
mert_cols = [c for c in mert.columns if c.startswith("stat_")]
mert_rename = {c: f"mert_{c}" for c in mert_cols}
mean_cols = [c for c in ssl_mean.columns if c.startswith("ssl_")]

m_full = merged.merge(ssl_stats[["file_name"] + stat_cols], on="file_name", how="inner")
m_full = m_full.merge(mert[["file_name"] + mert_cols].rename(columns=mert_rename), on="file_name", how="inner")
m_full = m_full.merge(ssl_mean[["file_name"] + mean_cols], on="file_name", how="inner")
print(f"FULL matrix: {len(m_full)} files x all features", flush=True)

X_hc = m_full[HC_FEATS].fillna(0).values.astype(np.float64)
X_ssl_stats = m_full[stat_cols].fillna(0).values.astype(np.float64)
X_mert = m_full[[mert_rename[c] for c in mert_cols]].fillna(0).values.astype(np.float64)
X_ssl_mean = m_full[mean_cols].fillna(0).values.astype(np.float64)
y = m_full["technique"].values
g_singer = m_full["singer_id"].values
g_tech = m_full["technique"].values
fnames_all = m_full["file_name"].values
n_classes = len(set(y))
print(f"classes={n_classes}, singers={len(set(g_singer))}", flush=True)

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

def run_cv(X, y_, groups, k=5, seed=SEED, clf_name="logreg", return_preds=False):
    fold = grouped_folds(groups, k=k, seed=seed)
    uars, preds = [], {}
    for f in range(k):
        tr, te = fold != f, fold == f
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        if clf_name == "logreg":
            clf = LogisticRegression(max_iter=3000, random_state=seed, C=1.0)
        elif clf_name == "svm":
            clf = SVC(kernel="rbf", random_state=seed, C=1.0)
        elif clf_name == "rf":
            clf = RandomForestClassifier(n_estimators=200, random_state=seed, max_depth=10)
        elif clf_name == "mlp":
            clf = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300,
                                random_state=seed, early_stopping=False)
        clf.fit(Xtr, y_[tr])
        yp = clf.predict(Xte)
        uars.append(uar(y_[te], yp))
        if return_preds:
            for i, j in enumerate(np.where(te)[0]):
                preds[fnames_all[j]] = yp[i]
    if return_preds:
        return float(np.mean(uars)), [float(u) for u in uars], preds
    return float(np.mean(uars)), [float(u) for u in uars]

results = {"n_files": int(len(m_full)), "n_classes": n_classes}

print("\n=== FORMAL MATRIX: technique (singer-grouped) ===", flush=True)
SETS = [("HC34", X_hc), ("SSLmean768", X_ssl_mean), ("SSLstats2304", X_ssl_stats),
        ("MERTstats2304", X_mert), ("HC+SSLstats", np.hstack([X_hc, X_ssl_stats])),
        ("HC+MERT", np.hstack([X_hc, X_mert]))]
pooled_preds = {}
for name, X in SETS:
    for clf_name in (["logreg", "mlp", "rf"] if X.shape[1] > 100 else ["logreg", "svm", "rf", "mlp"]):
        mu, folds, preds = run_cv(X, y, g_singer, clf_name=clf_name, return_preds=True)
        results[f"tech_{name}_{clf_name}"] = {"mean_uar": mu, "folds": folds}
        if clf_name in ("logreg", "mlp"):
            pooled_preds[f"{name}_{clf_name}"] = preds
        print(f"  {name:15s} {clf_name:7s} UAR={mu:.4f} folds={[round(u,3) for u in folds]}", flush=True)

print("\n=== Seed robustness (HC logreg + MERT mlp) ===", flush=True)
for name, X, clf_name in [("HC34", X_hc, "logreg"), ("MERTstats2304", X_mert, "mlp")]:
    seed_uars = []
    for seed in [SEED, 1, 2, 3, 4]:
        mu, _ = run_cv(X, y, g_singer, seed=seed, clf_name=clf_name)
        seed_uars.append(mu)
    results[f"seeds_{name}_{clf_name}"] = {"seed_uars": seed_uars,
                                           "mean": float(np.mean(seed_uars)),
                                           "std": float(np.std(seed_uars))}
    print(f"  {name} {clf_name}: {np.mean(seed_uars):.4f} +/- {np.std(seed_uars):.4f}", flush=True)

print("\n=== T2 singer-ID (technique-grouped, 20 classes) ===", flush=True)
for name, X in [("HC34", X_hc), ("SSLstats2304", X_ssl_stats), ("MERTstats2304", X_mert)]:
    for clf_name in ["logreg", "mlp"]:
        mu, folds = run_cv(X, g_singer, g_tech, clf_name=clf_name)
        results[f"singerid_{name}_{clf_name}"] = {"mean_uar": mu, "folds": folds}
        print(f"  {name:15s} {clf_name:7s} singerID-UAR={mu:.4f}", flush=True)

print("\n=== Permutation test HC34 logreg (200 perms) ===", flush=True)
fold = grouped_folds(g_singer, k=5, seed=SEED)
real_uars = []
for f in range(5):
    tr, te = fold != f, fold == f
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_hc[tr]); Xte = scaler.transform(X_hc[te])
    clf = LogisticRegression(max_iter=3000, random_state=SEED, C=1.0)
    clf.fit(Xtr, y[tr])
    real_uars.append(uar(y[te], clf.predict(Xte)))
real_mean = float(np.mean(real_uars))
rng = np.random.RandomState(777)
perm_uars = []
for p in range(200):
    yp = rng.permutation(y)
    pu = []
    for f in range(5):
        tr, te = fold != f, fold == f
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_hc[tr]); Xte = scaler.transform(X_hc[te])
        clf = LogisticRegression(max_iter=3000, random_state=SEED, C=1.0)
        clf.fit(Xtr, yp[tr])
        pu.append(uar(yp[te], clf.predict(Xte)))
    perm_uars.append(float(np.mean(pu)))
pval = float(np.mean(np.array(perm_uars) >= real_mean))
results["permutation_HC34"] = {"real_uar": real_mean, "perm_max": float(max(perm_uars)),
                               "perm_mean": float(np.mean(perm_uars)), "p_value": pval}
print(f"  real={real_mean:.4f} perm_max={max(perm_uars):.4f} p={pval}", flush=True)

print("\n=== Per-technique analysis ===", flush=True)
preds_main = pooled_preds["HC34_logreg"]
rows = []
for c in sorted(set(y)):
    mask = y == c
    names_c = fnames_all[mask]
    recalls = [preds_main[n] == c for n in names_c]
    vr = m_full.loc[mask, "voicing_ratio"].mean()
    rows.append({"technique": c, "n": int(mask.sum()),
                 "recall_HC": float(np.mean(recalls)),
                 "voicing_ratio_mean": float(vr)})
pt = pd.DataFrame(rows)
rho, p_sp = spearmanr(pt["voicing_ratio_mean"], pt["recall_HC"])
print(pt.to_string(index=False), flush=True)
print(f"Spearman(voicing_ratio, recall) rho={rho:.3f} p={p_sp:.4f}", flush=True)
results["per_technique"] = pt.to_dict(orient="records")
results["spearman_voicing_recall"] = {"rho": float(rho), "p": float(p_sp)}

conf_pairs = {}
for c in sorted(set(y)):
    mask = y == c
    names_c = fnames_all[mask]
    wrong = [preds_main[n] for n in names_c if preds_main[n] != c]
    if wrong:
        vals, counts = np.unique(wrong, return_counts=True)
        top = vals[np.argmax(counts)]
        conf_pairs[c] = {"top_confused_with": top, "count": int(np.max(counts)),
                         "n": int(mask.sum())}
results["confusion_pairs_HC"] = conf_pairs

with open(f"{BASE}/formal_matrix_results.json", "w") as fo:
    json.dump(results, fo, indent=2, default=str)
print("\nSaved formal_matrix_results.json", flush=True)
