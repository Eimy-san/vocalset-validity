import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

SEED = 20250911
BASE = "/root/vocalset_pilot"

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

merged = f0_df[["file_name", "singer_id", "technique"] + F0_FEATS].merge(
    spec_df[["file_name"] + SPEC_FEATS].rename(columns={c: f"spec_{c}" for c in SPEC_FEATS}),
    on="file_name", how="inner")
HC_FEATS = F0_FEATS + [f"spec_{c}" for c in SPEC_FEATS]
stat_cols = [c for c in ssl_stats.columns if c.startswith("stat_")]
mert_cols = [c for c in mert.columns if c.startswith("stat_")]

m_full = merged.merge(ssl_stats[["file_name"] + stat_cols], on="file_name", how="inner")
m_full = m_full.merge(mert[["file_name"] + mert_cols], on="file_name", how="inner",
                      suffixes=("", "_mert"))

singers_in_data = sorted(set(m_full["singer_id"]))
official_train = ["f1", "f3", "f4", "f5", "f6", "f7", "f9",
                  "m1", "m2", "m4", "m6", "m7", "m8", "m9", "m11"]
official_test = [s for s in singers_in_data if s not in official_train]
print(f"singers in data: {len(singers_in_data)}, official test: {official_test}", flush=True)

X_hc = m_full[HC_FEATS].fillna(0).values
X_mert = m_full[mert_cols].fillna(0).values
y = m_full["technique"].values
singer = m_full["singer_id"].values
tr = np.isin(singer, official_train)
te = np.isin(singer, official_test)
print(f"train={tr.sum()} test={te.sum()}", flush=True)

def uar(y_true, y_pred):
    rec = []
    for c in set(y_true):
        mask = y_true == c
        if mask.sum() == 0:
            continue
        rec.append((y_pred[mask] == c).mean())
    return float(np.mean(rec))

results = {}
for name, X in [("HC34", X_hc), ("MERTstats2304", X_mert),
                ("HC+MERT", np.hstack([X_hc, X_mert]))]:
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X[tr])
    Xte = scaler.transform(X[te])
    clf = LogisticRegression(max_iter=3000, random_state=SEED, C=1.0)
    clf.fit(Xtr, y[tr])
    yp = clf.predict(Xte)
    u = uar(y[te], yp)
    results[f"official_{name}_logreg"] = u
    per_class = {}
    for c in sorted(set(y[te])):
        mask = y[te] == c
        per_class[c] = float((yp[mask] == c).mean())
    results[f"official_{name}_per_class"] = per_class
    print(f"  OFFICIAL SPLIT {name:15s} logreg UAR={u:.4f}", flush=True)

diffs = []
for c in sorted(set(y[te])):
    hc_r = results["official_HC34_per_class"][c]
    mert_r = results["official_MERTstats2304_per_class"][c]
    diffs.append((c, hc_r, mert_r))
diffs.sort(key=lambda t: t[2] - t[1])
print("\n  per-class recall (HC vs MERT), sorted by MERT-minus-HC:", flush=True)
for c, hc_r, mert_r in diffs:
    print(f"    {c:25s} HC={hc_r:.3f} MERT={mert_r:.3f} diff={mert_r - hc_r:+.3f}", flush=True)

with open(f"{BASE}/official_split_results.json", "w") as fo:
    json.dump(results, fo, indent=2)
print("Saved official_split_results.json", flush=True)
