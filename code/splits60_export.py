import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

BASE = "/root/vocalset_pilot"
SEED = 20250911

f0_df = pd.read_csv(f"{BASE}/f0_features.csv").drop_duplicates(subset="file_name", keep="first").dropna(subset=["technique"]).reset_index(drop=True)
spec_df = pd.read_csv(f"{BASE}/spectral_features.csv").drop_duplicates(subset="file_name", keep="first").dropna(subset=["technique"]).reset_index(drop=True)
mert = pd.read_csv(f"{BASE}/mert_stats_features.csv").drop_duplicates(subset="file_name", keep="first")

F0_FEATS = ["f0_mean", "f0_median", "f0_std", "f0_min", "f0_max", "f0_range",
            "f0_iqr", "jitter_local", "jitter_rap", "vib_rate", "vib_extent",
            "amp_mean", "amp_std", "amp_range", "amp_cv", "tremolo_rate",
            "voicing_ratio", "contour_slope", "n_direction_changes", "n_frames",
            "n_voiced_frames"]
SPEC_FEATS = ["duration_s", "loudness_db", "spr_db", "spr_mean_db", "hnr_proxy_db",
              "vib_rate", "vib_extent", "jitter_local", "band_ratio_spr_d",
              "hf_ratio", "flatness", "zcr", "centroid_hz"]
mert_cols = [c for c in mert.columns if c.startswith("stat_")]
mert_rename = {c: f"mert_{c}" for c in mert_cols}

merged = f0_df[["file_name", "singer_id", "technique"] + F0_FEATS].merge(
    spec_df[["file_name"] + SPEC_FEATS].rename(columns={c: f"spec_{c}" for c in SPEC_FEATS}),
    on="file_name", how="inner")
m_full = merged.merge(mert[["file_name"] + mert_cols].rename(columns=mert_rename), on="file_name", how="inner")

HC_FEATS = F0_FEATS + [f"spec_{c}" for c in SPEC_FEATS]
X_hc = m_full[HC_FEATS].fillna(0).values
X_mert = m_full[[mert_rename[c] for c in mert_cols]].fillna(0).values.astype(np.float64)
y = m_full["technique"].values
singer = m_full["singer_id"].values
singers = sorted(set(singer))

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

rng = np.random.RandomState(4242)
hc_u, mert_u, test_singers = [], [], []
for s_i in range(60):
    perm = rng.permutation(singers)
    test_s = list(perm[:5])
    train_s = list(perm[5:])
    tr_i = np.isin(singer, train_s)
    te_i = np.isin(singer, test_s)
    mert_u.append(fit_eval(X_mert, tr_i, te_i))
    hc_u.append(fit_eval(X_hc, tr_i, te_i))
    test_singers.append(test_s)
    if (s_i + 1) % 20 == 0:
        print(f"{s_i+1}/60 done", flush=True)

out = {"hc_uars": hc_u, "mert_uars": mert_u,
       "delta_mean": float(np.mean(np.array(mert_u) - np.array(hc_u))),
       "test_singers": test_singers}
with open(f"{BASE}/splits60_export.json", "w") as fh:
    json.dump(out, fh)
print("delta check:", out["delta_mean"])
print("Saved splits60_export.json")
