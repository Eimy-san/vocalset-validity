import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

SEED = 20250911
BASE = "/root/vocalset_pilot"

f0_df = pd.read_csv(f"{BASE}/f0_features.csv").dropna(subset=["technique"]).reset_index(drop=True)
spec_df = pd.read_csv(f"{BASE}/spectral_features.csv").dropna(subset=["technique"]).reset_index(drop=True)
ssl_stats = pd.read_csv(f"{BASE}/ssl_stats_features.csv")
ssl_mean = pd.read_csv(f"{BASE}/ssl_wav2vec2_features.csv")

F0_FEATS = ["f0_mean", "f0_median", "f0_std", "f0_min", "f0_max", "f0_range",
            "f0_iqr", "jitter_local", "jitter_rap", "vib_rate", "vib_extent",
            "amp_mean", "amp_std", "amp_range", "amp_cv", "tremolo_rate",
            "voicing_ratio", "contour_slope", "n_direction_changes", "n_frames",
            "n_voiced_frames"]
SPEC_FEATS = ["duration_s", "loudness_db", "spr_db", "spr_mean_db", "hnr_proxy_db",
              "vib_rate", "vib_extent", "jitter_local", "band_ratio_spr_d",
              "hf_ratio", "flatness", "zcr", "centroid_hz"]

merged = f0_df[["file_name", "singer_id", "technique"] + F0_FEATS].merge(
    spec_df[["file_name"] + SPEC_FEATS].rename(columns={c: f"spec_{c}" for c in SPEC_FEATS}),
    on="file_name", how="inner")

HC_FEATS = F0_FEATS + [f"spec_{c}" for c in SPEC_FEATS]
merged["hc"] = merged[HC_FEATS].fillna(0).values.tolist()

stat_cols = [c for c in ssl_stats.columns if c.startswith("stat_")]
mean_cols = [c for c in ssl_mean.columns if c.startswith("ssl_")]
m2 = merged.merge(ssl_stats[["file_name"] + stat_cols], on="file_name", how="inner")
m2["sslstats"] = m2[stat_cols].fillna(0).values.tolist()
m3 = merged.merge(ssl_mean[["file_name"] + mean_cols], on="file_name", how="inner")
m3["sslmean"] = m3[mean_cols].fillna(0).values.tolist()

print(f"handcrafted rows: {len(merged)}, +ssl_stats: {len(m2)}, +ssl_mean: {len(m3)}", flush=True)

X_hc = np.vstack(merged["hc"].values)
y_hc = merged["technique"].values
g_hc = merged["singer_id"].values

X_fuse_stats = np.hstack([np.vstack(m2["hc"].values), np.vstack(m2["sslstats"].values)])
y_fuse = m2["technique"].values
g_fuse = m2["singer_id"].values

X_fuse_mean = np.hstack([np.vstack(m3["hc"].values), np.vstack(m3["sslmean"].values)])

def grouped_folds(groups, k=5, seed=SEED):
    rng = np.random.RandomState(seed)
    unique = sorted(set(groups))
    order = rng.permutation(len(unique))
    fold_of = {unique[order[i]]: i % k for i in range(len(unique))}
    return np.array([fold_of[g] for g in groups])

def uar(y_true, y_pred):
    recalls = []
    for c in set(y_true):
        mask = y_true == c
        if mask.sum() == 0:
            continue
        recalls.append((y_pred[mask] == c).mean())
    return float(np.mean(recalls))

def run_cv(X, y, groups, k=5, seed=SEED, clf_name="logreg"):
    fold = grouped_folds(groups, k=k, seed=seed)
    uars = []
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
        clf.fit(Xtr, y[tr])
        uars.append(uar(y[te], clf.predict(Xte)))
    return float(np.mean(uars)), [float(u) for u in uars]

results = {}

print("\n=== GATE 1: seed variance of handcrafted headline ===", flush=True)
for clf_name in ["logreg", "svm", "rf"]:
    seed_uars = []
    for seed in [SEED, 1, 2, 3, 4]:
        mu, folds = run_cv(X_hc, y_hc, g_hc, seed=seed, clf_name=clf_name)
        seed_uars.append(mu)
        print(f"  {clf_name} seed={seed}: UAR={mu:.4f}", flush=True)
    results[f"gate1_hc_{clf_name}"] = {"seed_uars": seed_uars,
                                       "mean": float(np.mean(seed_uars)),
                                       "std": float(np.std(seed_uars))}
    print(f"  -> {clf_name} mean={np.mean(seed_uars):.4f} +/- {np.std(seed_uars):.4f}", flush=True)

print("\n=== GATE 2: fusion handcrafted + SSL ===", flush=True)
for name, X, y, g in [("hc+sslstats", X_fuse_stats, y_fuse, g_fuse),
                      ("hc+sslmean", X_fuse_mean, m3["technique"].values, m3["singer_id"].values)]:
    for clf_name in ["logreg", "mlp", "rf"]:
        mu, folds = run_cv(X, y, g, clf_name=clf_name)
        results[f"gate2_{name}_{clf_name}"] = {"mean_uar": mu, "folds": folds}
        print(f"  {name} {clf_name}: UAR={mu:.4f} folds={[round(u,3) for u in folds]}", flush=True)

print("\n=== GATE 3: permutation test (LogReg hc, seed 20250911 folds) ===", flush=True)
fold = grouped_folds(g_hc, k=5, seed=SEED)
real_uars = []
for f in range(5):
    tr, te = fold != f, fold == f
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_hc[tr])
    Xte = scaler.transform(X_hc[te])
    clf = LogisticRegression(max_iter=3000, random_state=SEED, C=1.0)
    clf.fit(Xtr, y_hc[tr])
    real_uars.append(uar(y_hc[te], clf.predict(Xte)))
real_mean = float(np.mean(real_uars))
print(f"  real UAR = {real_mean:.4f}", flush=True)
rng = np.random.RandomState(777)
perm_uars = []
for p in range(200):
    yp = rng.permutation(y_hc)
    pu = []
    for f in range(5):
        tr, te = fold != f, fold == f
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_hc[tr])
        Xte = scaler.transform(X_hc[te])
        clf = LogisticRegression(max_iter=3000, random_state=SEED, C=1.0)
        clf.fit(Xtr, yp[tr])
        pu.append(uar(yp[te], clf.predict(Xte)))
    perm_uars.append(float(np.mean(pu)))
    if (p + 1) % 50 == 0:
        print(f"  perm {p+1}/200 done, max so far {max(perm_uars):.4f}", flush=True)
pval = float(np.mean(np.array(perm_uars) >= real_mean))
results["gate3_permutation"] = {"real_uar": real_mean, "perm_max": float(max(perm_uars)),
                                "perm_mean": float(np.mean(perm_uars)), "p_value": pval,
                                "n_perms": 200}
print(f"  perm-null mean={np.mean(perm_uars):.4f} max={max(perm_uars):.4f} -> p={pval:.4f}", flush=True)

with open(f"{BASE}/gates_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved gates_results.json", flush=True)
