import json
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

BASE = "/root/vocalset_pilot"
SEED = 20250911

f0_df = pd.read_csv(f"{BASE}/f0_features.csv").drop_duplicates(subset="file_name", keep="first").dropna(subset=["technique"]).reset_index(drop=True)
spec_df = pd.read_csv(f"{BASE}/spectral_features.csv").drop_duplicates(subset="file_name", keep="first").dropna(subset=["technique"]).reset_index(drop=True)
ssl_stats = pd.read_csv(f"{BASE}/ssl_stats_features.csv").drop_duplicates(subset="file_name", keep="first")
mert = pd.read_csv(f"{BASE}/mert_stats_features.csv").drop_duplicates(subset="file_name", keep="first")

F0_FEATS = ["f0_mean", "f0_median", "f0_std", "f0_min", "f0_max", "f0_range",
            "f0_iqr", "jitter_local", "jitter_rap", "vib_rate", "vib_extent",
            "amp_mean", "amp_std", "amp_range", "amp_cv", "tremolo_rate",
            "voicing_ratio", "contour_slope", "n_direction_changes", "n_frames",
            "n_voiced_frames"]
SPEC_FEATS = ["duration_s", "loudness_db", "spr_db", "spr_mean_db", "hnr_proxy_db",
              "vib_rate", "vib_extent", "jitter_local", "band_ratio_spr_d",
              "hf_ratio", "flatness", "zcr", "centroid_hz"]

stat_cols = [c for c in ssl_stats.columns if c.startswith("stat_")]
mert_cols = [c for c in mert.columns if c.startswith("stat_")]
mert_rename = {c: f"mert_{c}" for c in mert_cols}

merged = f0_df[["file_name", "singer_id", "technique"] + F0_FEATS].merge(
    spec_df[["file_name"] + SPEC_FEATS].rename(columns={c: f"spec_{c}" for c in SPEC_FEATS}),
    on="file_name", how="inner")
m_full = merged.merge(ssl_stats[["file_name"] + stat_cols], on="file_name", how="inner")
m_full = m_full.merge(mert[["file_name"] + mert_cols].rename(columns=mert_rename), on="file_name", how="inner")
print("rows:", len(m_full), flush=True)

HC_FEATS = F0_FEATS + [f"spec_{c}" for c in SPEC_FEATS]
X_hc = m_full[HC_FEATS].fillna(0).values
X_mert = m_full[[mert_rename[c] for c in mert_cols]].fillna(0).values.astype(np.float64)
y = m_full["technique"].values
singer = m_full["singer_id"].values
fnames = m_full["file_name"].values
singers = sorted(set(singer))
official_train = ["f1", "f3", "f4", "f5", "f6", "f7", "f9", "m1", "m2", "m4", "m6", "m7", "m8", "m9", "m11"]
official_test = ["f2", "f8", "m3", "m5", "m10"]

def uar(y_true, y_pred):
    rec = []
    for c in set(y_true):
        mask = y_true == c
        if mask.sum() == 0:
            continue
        rec.append((y_pred[mask] == c).mean())
    return float(np.mean(rec))

def fit_eval(X, tr, te):
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X[tr])
    Xte = scaler.transform(X[te])
    clf = LogisticRegression(max_iter=3000, random_state=SEED, C=1.0)
    clf.fit(Xtr, y[tr])
    return uar(y[te], clf.predict(Xte))

results = {}

print("=== PART B-fix: official split (MERT correct) ===", flush=True)
tr = np.isin(singer, official_train)
te = np.isin(singer, official_test)
for name, X in [("MERTstats2304", X_mert), ("HC+MERT", np.hstack([X_hc, X_mert]).astype(np.float64))]:
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X[tr])
    Xte = scaler.transform(X[te])
    clf = LogisticRegression(max_iter=3000, random_state=SEED, C=1.0)
    clf.fit(Xtr, y[tr])
    yp = clf.predict(Xte)
    yte = y[te]
    rng = np.random.RandomState(999)
    boot = []
    for b in range(1000):
        idx = rng.randint(0, len(yte), len(yte))
        boot.append(uar(yte[idx], yp[idx]))
    results[f"official_boot_{name}"] = {"point": uar(yte, yp),
                                        "ci_lo": float(np.percentile(boot, 2.5)),
                                        "ci_hi": float(np.percentile(boot, 97.5))}
    print(f"  {name}: {uar(yte, yp):.4f} CI[{np.percentile(boot, 2.5):.4f}, {np.percentile(boot, 97.5):.4f}]", flush=True)

print("=== PART A-fix: 60 random 5-singer splits (MERT correct) ===", flush=True)
rng = np.random.RandomState(4242)
deltas, mert_uars, hc_uars = [], [], []
for s_i in range(60):
    perm = rng.permutation(singers)
    test_s = list(perm[:5])
    train_s = list(perm[5:])
    tr_i = np.isin(singer, train_s)
    te_i = np.isin(singer, test_s)
    mert_u = fit_eval(X_mert, tr_i, te_i)
    hc_u = fit_eval(X_hc, tr_i, te_i)
    deltas.append(mert_u - hc_u)
    mert_uars.append(mert_u)
    hc_uars.append(hc_u)
    if (s_i + 1) % 10 == 0:
        print(f"  {s_i+1}/60 splits, mean delta {np.mean(deltas):+.4f}", flush=True)
results["random_5singer_splits"] = {
    "n_splits": 60,
    "delta_mean": float(np.mean(deltas)), "delta_std": float(np.std(deltas)),
    "delta_min": float(np.min(deltas)), "delta_max": float(np.max(deltas)),
    "frac_delta_gt_0": float(np.mean(np.array(deltas) > 0)),
    "frac_delta_gt_005": float(np.mean(np.array(deltas) > 0.05)),
    "frac_delta_gt_010": float(np.mean(np.array(deltas) > 0.10)),
    "hc_mean": float(np.mean(hc_uars)), "hc_std": float(np.std(hc_uars)),
    "mert_mean": float(np.mean(mert_uars)), "mert_std": float(np.std(mert_uars)),
}
print(f"  delta(MERT-HC): mean={np.mean(deltas):+.4f} sd={np.std(deltas):.4f} "
      f"range[{np.min(deltas):+.3f},{np.max(deltas):+.3f}] "
      f"P(delta>0)={np.mean(np.array(deltas)>0):.2f} P(>0.05)={np.mean(np.array(deltas)>0.05):.2f}", flush=True)

print("=== PART C-fix: pooled CV preds + per-class Clopper-Pearson CI (MERT correct) ===", flush=True)
def grouped_folds(groups, k=5, seed=SEED):
    rng2 = np.random.RandomState(seed)
    unique = sorted(set(groups))
    order = rng2.permutation(len(unique))
    fold_of = {unique[order[i]]: i % k for i in range(len(unique))}
    return np.array([fold_of[g] for g in groups])

fold = grouped_folds(singer, k=5, seed=SEED)
yp_all = {}
fold_uars = []
for f in range(5):
    trm, tem = fold != f, fold == f
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_mert[trm])
    Xte = scaler.transform(X_mert[tem])
    clf = LogisticRegression(max_iter=3000, random_state=SEED, C=1.0)
    clf.fit(Xtr, y[trm])
    yp = clf.predict(Xte)
    fold_uars.append(uar(y[tem], yp))
    for i, j in enumerate(np.where(tem)[0]):
        yp_all[fnames[j]] = yp[i]
print(f"  MERT pooled fold_uars: {[round(u,4) for u in fold_uars]} mean={np.mean(fold_uars):.4f}", flush=True)
cls_table = {}
for c in sorted(set(y)):
    correct = np.array([1.0 if yp_all[fn] == c else 0.0
                        for fn, yy in zip(fnames, y) if yy == c])
    n = len(correct)
    ksum = correct.sum()
    lo = beta_dist.ppf(0.025, ksum, n - ksum + 1) if ksum > 0 else 0.0
    hi = beta_dist.ppf(0.975, ksum + 1, n - ksum) if ksum < n else 1.0
    cls_table[c] = {"n": int(n), "recall": float(ksum / n),
                    "ci_lo": float(lo), "ci_hi": float(hi)}
results["pooled_cv_perclass_MERT"] = {"fold_uars": fold_uars,
                                      "mean": float(np.mean(fold_uars)),
                                      "per_class": cls_table}

conf_mert = {}
for c in sorted(set(y)):
    wrong = [yp_all[fn] for fn, yy in zip(fnames, y) if yy == c and yp_all[fn] != c]
    n_c = sum(1 for yy in y if yy == c)
    if wrong:
        vals, cnts = np.unique(wrong, return_counts=True)
        j = int(np.argmax(cnts))
        conf_mert[c] = {"top_confused_with": str(vals[j]), "count": int(cnts[j]), "n": int(n_c)}
    else:
        conf_mert[c] = {"top_confused_with": None, "count": 0, "n": int(n_c)}
results["confusion_pairs_MERT"] = conf_mert

with open(f"{BASE}/stability_fix_results.json", "w") as fh:
    json.dump(results, fh, indent=1)
print("Saved stability_fix_results.json", flush=True)
