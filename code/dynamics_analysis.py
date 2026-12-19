import json
import numpy as np
import pandas as pd
import scipy.io.wavfile as wavfile
import os
import subprocess
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

SEED = 20250911
BASE = "/root/vocalset_pilot"
EPS = 1e-8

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
mert = pd.read_csv(f"{BASE}/mert_stats_features.csv").drop_duplicates(
    subset="file_name", keep="first"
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

merged = f0_df[
    ["file_name", "singer_id", "technique", "music_type", "vowel"] + F0_FEATS
].merge(
    spec_df[["file_name"] + SPEC_FEATS].rename(
        columns={c: f"spec_{c}" for c in SPEC_FEATS}
    ),
    on="file_name",
    how="inner",
)
mert_cols = [c for c in mert.columns if c.startswith("stat_")]
mert_rename = {c: f"mert_{c}" for c in mert_cols}
merged = merged.merge(
    mert[["file_name"] + mert_cols].rename(columns=mert_rename),
    on="file_name",
    how="inner",
)
print(f"analysis frame: {len(merged)} files", flush=True)

# ---- raw (unnormalized) loudness from original audio ----
result = subprocess.run(
    ["find", f"{BASE}/raw/vocalset_audio", "-name", "*.wav", "-type", "f"],
    capture_output=True,
    text=True,
)
wav_lookup = {}
for line in result.stdout.strip().split("\n"):
    if not line:
        continue
    wav_lookup[os.path.basename(line).replace(".wav", "")] = line
print(f"wav lookup: {len(wav_lookup)} files", flush=True)

TARGET_SR = 16000


def downsample(audio, sr_orig, target_sr):
    if sr_orig == target_sr:
        return audio
    ratio = sr_orig / target_sr
    n_out = int(len(audio) / ratio)
    idx = np.linspace(0, len(audio) - 1, n_out).astype(int)
    return audio[idx]


def raw_loudness_db(path):
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if data.dtype == np.int16:
        audio = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        audio = data.astype(np.float64) / 2147483648.0
    else:
        audio = data.astype(np.float64)
    audio = downsample(audio, sr, TARGET_SR)
    rms = float(np.sqrt(np.mean(audio * audio)))
    return float(20.0 * np.log10(rms + EPS))


loud_raw = {}
missing = []
for fn in merged["file_name"].values:
    p = wav_lookup.get(fn)
    if p is None:
        missing.append(fn)
        continue
    loud_raw[fn] = raw_loudness_db(p)
print(f"raw loudness computed: {len(loud_raw)}, missing: {len(missing)}", flush=True)
merged = merged[merged["file_name"].isin(loud_raw)].reset_index(drop=True)
merged["loudness_db_raw"] = merged["file_name"].map(loud_raw)

HC_FEATS = F0_FEATS + [f"spec_{c}" for c in SPEC_FEATS]
X_hc_orig = merged[HC_FEATS].fillna(0).values.astype(np.float64)
hc_raw = [c for c in HC_FEATS if c != "spec_loudness_db"] + ["loudness_db_raw"]
X_hc_raw = merged[hc_raw].fillna(0).values.astype(np.float64)
X_mert = merged[[mert_rename[c] for c in mert_cols]].fillna(0).values.astype(np.float64)
y = merged["technique"].values
g = merged["singer_id"].values
fnames = merged["file_name"].values


def grouped_folds(groups, k=5, seed=SEED):
    rng = np.random.RandomState(seed)
    unique = sorted(set(groups))
    order = rng.permutation(len(unique))
    fold_of = {unique[order[i]]: i % k for i in range(len(unique))}
    return np.array([fold_of[gg] for gg in groups])


def uar(y_true, y_pred):
    return float(
        np.mean([(y_pred[y_true == c] == c).mean() for c in np.unique(y_true)])
    )


def cv_logreg(X, y_, groups):
    fold = grouped_folds(groups)
    uars, per_class = [], {}
    for f in range(5):
        tr, te = fold != f, fold == f
        sc = StandardScaler()
        Xtr, Xte = sc.fit_transform(X[tr]), sc.transform(X[te])
        clf = LogisticRegression(max_iter=3000, random_state=SEED, C=1.0)
        clf.fit(Xtr, y_[tr])
        yp = clf.predict(Xte)
        uars.append(uar(y_[te], yp))
        for c in np.unique(y_):
            m = y_[te] == c
            if m.sum():
                per_class.setdefault(c, []).append(float((yp[m] == c).mean()))
    return (
        float(np.mean(uars)),
        [float(u) for u in uars],
        {k: float(np.mean(v)) for k, v in per_class.items()},
    )


def cv_with_proba(X, y_, groups):
    fold = grouped_folds(groups)
    uars, proba = [], {}
    classes = None
    for f in range(5):
        tr, te = fold != f, fold == f
        sc = StandardScaler()
        Xtr, Xte = sc.fit_transform(X[tr]), sc.transform(X[te])
        clf = LogisticRegression(max_iter=3000, random_state=SEED, C=1.0)
        clf.fit(Xtr, y_[tr])
        classes = clf.classes_
        P = clf.predict_proba(Xte)
        uars.append(uar(y_[te], classes[P.argmax(axis=1)]))
        for i, j in enumerate(np.where(te)[0]):
            proba[fnames[j]] = dict(zip(classes.tolist(), P[i].tolist()))
    return float(np.mean(uars)), [float(u) for u in uars], proba


out = {"n_files": int(len(merged)), "seed": SEED}

# ---- 17-class CV, original vs raw-loudness HC34 ----
for tag, X in [("hc34_orig", X_hc_orig), ("hc34_rawloud", X_hc_raw)]:
    mu, folds, pc = cv_logreg(X, y, g)
    out[f"tech17_{tag}_logreg"] = {
        "mean_uar": mu,
        "folds": folds,
        "per_class_recall": pc,
    }
    print(f"17-class {tag}: {mu:.4f} folds={[round(u, 3) for u in folds]}", flush=True)

dyn_classes = [
    "Slow_Legato_Forte",
    "Slow_Legato_Piano",
    "Fast_Articulated_Forte",
    "Fast_Articulated_Piano",
]


# ---- paired ranking with the 17-class model ----
def pair_key(fn):
    t = [x for x in fn.replace(".wav", "").split("_") if x not in ("forte", "piano")]
    return "_".join(t)


merged["pk"] = [pair_key(f) for f in fnames]
pair_rows = []
for pk, grp in merged.groupby("pk"):
    if grp["technique"].nunique() != 2:
        continue
    forte_row = grp[grp["technique"].str.endswith("_Forte")]
    piano_row = grp[grp["technique"].str.endswith("_Piano")]
    if len(forte_row) == 1 and len(piano_row) == 1:
        ctx = (
            "slow_legato"
            if "_slow_" in pk
            else ("fast_articulated" if "_fast_" in pk else None)
        )
        if ctx:
            pair_rows.append(
                {
                    "pk": pk,
                    "ctx": ctx,
                    "forte_file": forte_row["file_name"].iloc[0],
                    "piano_file": piano_row["file_name"].iloc[0],
                    "singer": forte_row["singer_id"].iloc[0],
                }
            )
pairs_df = pd.DataFrame(pair_rows)
print(f"pairs: {pairs_df['ctx'].value_counts().to_dict()}", flush=True)


def clopper_pearson(k, n, alpha=0.05):
    from scipy.stats import beta

    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return [round(float(lo), 4), round(float(hi), 4)]


for tag, X in [("hc34_orig", X_hc_orig), ("hc34_rawloud", X_hc_raw), ("mert", X_mert)]:
    _, _, proba = cv_with_proba(X, y, g)
    res = {}
    for ctx, fcls, pcls in [
        ("slow_legato", "Slow_Legato_Forte", "Slow_Legato_Piano"),
        ("fast_articulated", "Fast_Articulated_Forte", "Fast_Articulated_Piano"),
    ]:
        sub = pairs_df[pairs_df["ctx"] == ctx]
        correct, n, ties = 0, 0, 0
        singers = {}
        for _, r in sub.iterrows():
            if r["forte_file"] not in proba or r["piano_file"] not in proba:
                continue
            pf, pp = proba[r["forte_file"]], proba[r["piano_file"]]
            s = (pf[fcls] - pf[pcls]) - (pp[fcls] - pp[pcls])
            if abs(s) < 1e-12:
                ties += 1
                ok = 0
            else:
                ok = int(s > 0)
                correct += ok
            n += 1
            singers.setdefault(r["singer"], []).append(ok)
        res[ctx] = {
            "n_pairs": n,
            "n_correct": correct,
            "accuracy": round(correct / n, 4) if n else None,
            "ci95": clopper_pearson(correct, n) if n else None,
            "n_ties": ties,
            "n_singers": len(singers),
            "per_singer": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(singers.items())},
        }
    out[f"paired_ranking_{tag}"] = res
    print(
        f"paired ranking {tag}: "
        + str({k: (v["accuracy"], v["n_pairs"]) for k, v in res.items()}),
        flush=True,
    )

# ---- binary forte vs piano, singer-grouped CV ----
for ctx, fcls, pcls in [
    ("slow_legato", "Slow_Legato_Forte", "Slow_Legato_Piano"),
    ("fast_articulated", "Fast_Articulated_Forte", "Fast_Articulated_Piano"),
]:
    sub = merged[merged["technique"].isin([fcls, pcls])]
    yb = (sub["technique"] == fcls).astype(int).values
    gb = sub["singer_id"].values
    for tag, Xall in [
        ("hc34_orig", X_hc_orig),
        ("hc34_rawloud", X_hc_raw),
        ("mert", X_mert),
    ]:
        idx = [merged.index.get_loc(i) for i in sub.index]
        X = Xall[idx]
        fold = grouped_folds(gb)
        uars = []
        for f in range(5):
            tr, te = fold != f, fold == f
            sc = StandardScaler()
            Xtr, Xte = sc.fit_transform(X[tr]), sc.transform(X[te])
            clf = LogisticRegression(max_iter=3000, random_state=SEED, C=1.0)
            clf.fit(Xtr, yb[tr])
            yp = clf.predict(Xte)
            uars.append(uar(yb[te], yp))
        out[f"binary_{ctx}_{tag}"] = {
            "mean_uar": float(np.mean(uars)),
            "folds": [float(u) for u in uars],
            "n_pos": int((yb == 1).sum()),
            "n_neg": int((yb == 0).sum()),
            "n_singers": int(len(set(gb))),
        }
        print(f"binary {ctx} {tag}: {np.mean(uars):.4f}", flush=True)

with open(f"{BASE}/dynamics_results.json", "w") as f:
    json.dump(out, f, indent=1)
print("Saved dynamics_results.json", flush=True)
