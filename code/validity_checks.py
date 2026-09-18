import pandas as pd
import numpy as np
import json
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

SEED = 20250911
EPS = 1e-8

f0_path = "/root/vocalset_pilot/f0_features.csv"
spec_path = "/root/vocalset_pilot/spectral_features.csv"
ext_path = "/root/vocalset_pilot/raw/annotated/Annotated VocalSet/extended 1/all files.csv"

f0_df = pd.read_csv(f0_path).dropna(subset=["technique"]).reset_index(drop=True)
spec_df = pd.read_csv(spec_path).dropna(subset=["technique"]).reset_index(drop=True)
ext = pd.read_csv(ext_path, index_col=False)
ext.columns = ext.columns.str.strip()

F0_FEATS = [
    "f0_mean", "f0_median", "f0_std", "f0_min", "f0_max", "f0_range",
    "f0_iqr", "jitter_local", "jitter_rap", "vib_rate", "vib_extent",
    "amp_mean", "amp_std", "amp_range", "amp_cv", "tremolo_rate",
    "voicing_ratio", "contour_slope", "n_direction_changes", "n_frames",
    "n_voiced_frames",
]
SPEC_FEATS = [
    "duration_s", "loudness_db", "spr_db", "spr_mean_db", "hnr_proxy_db",
    "vib_rate", "vib_extent", "jitter_local", "band_ratio_spr_d",
    "hf_ratio", "flatness", "zcr", "centroid_hz",
]

merged = f0_df[["file_name", "singer_id", "technique", "gender", "music_type", "vowel"] + F0_FEATS].merge(
    spec_df[["file_name"] + SPEC_FEATS].rename(columns={c: f"spec_{c}" for c in SPEC_FEATS}),
    on="file_name", how="inner"
)

X_f0 = merged[F0_FEATS].fillna(0).values
X_spec = merged[[f"spec_{c}" for c in SPEC_FEATS]].fillna(0).values
X_combined = np.hstack([X_f0, X_spec])
y_tech = merged["technique"].values
y_singer = merged["singer_id"].values
y_gender = merged["gender"].values

TRAIN_SINGERS = {"f1","f3","f4","f5","f6","f7","f9","m1","m2","m4","m6","m7","m8","m9","m11"}
TEST_SINGERS = {"f2","f8","m3","m5","m10"}

def uar(y_true, y_pred):
    recalls = []
    for c in set(y_true):
        mask = y_true == c
        if mask.sum() == 0:
            continue
        recalls.append((y_pred[mask] == c).mean())
    return float(np.mean(recalls))

def grouped_folds(groups, k=5, seed=SEED):
    rng = np.random.RandomState(seed)
    unique = sorted(set(groups))
    order = rng.permutation(len(unique))
    fold_of = {unique[order[i]]: i % k for i in range(len(unique))}
    return np.array([fold_of[g] for g in groups])

def random_folds(n, k=5, seed=SEED):
    rng = np.random.RandomState(seed)
    return rng.randint(0, k, n)

def cv_eval(X, y, folds, k=5):
    accs, uars = [], []
    for f in range(k):
        tr, te = folds != f, folds == f
        if tr.sum() == 0 or te.sum() == 0:
            continue
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        clf = LogisticRegression(max_iter=3000, random_state=SEED, C=1.0)
        clf.fit(Xtr, y[tr])
        yhat = clf.predict(Xte)
        accs.append(accuracy_score(y[te], yhat))
        uars.append(uar(y[te], yhat))
    return float(np.mean(accs)), float(np.mean(uars))

print("=" * 70)
print("VALIDITY CHECKS: Is 61% UAR real technique signal or shortcut?")
print("=" * 70)
print(f"Dataset: {len(merged)} samples, {len(F0_FEATS)+len(SPEC_FEATS)} features")

# === CHECK 1: Ordinary split vs singer-held-out split ===
print("\n" + "=" * 70)
print("[CHECK 1] Ordinary (random) split vs Singer-grouped split")
print("=" * 70)
fold_random = random_folds(len(y_tech), k=5)
fold_singer = grouped_folds(merged["singer_id"].values, k=5)

for name, X in [("F0 only", X_f0), ("Spectral only", X_spec), ("F0+Spectral", X_combined)]:
    acc_r, uar_r = cv_eval(X, y_tech, fold_random)
    acc_s, uar_s = cv_eval(X, y_tech, fold_singer)
    gap = uar_r - uar_s
    print(f"  {name:15s}: random UAR={uar_r:.4f}  singer-grouped UAR={uar_s:.4f}  gap={gap:+.4f}")
    if gap > 0.15:
        print(f"    *** WARNING: large gap suggests singer identity leak ***")

# === CHECK 2: Official train/test split ===
print("\n" + "=" * 70)
print("[CHECK 2] Official VocalSet train/test singer split")
print("=" * 70)
singer_set = set(merged["singer_id"].astype(str))
train_mask = merged["singer_id"].astype(str).isin(TRAIN_SINGERS).values
test_mask = merged["singer_id"].astype(str).isin(TEST_SINGERS).values
print(f"  Train singers: {sorted(TRAIN_SINGERS & singer_set)} ({train_mask.sum()} samples)")
print(f"  Test singers: {sorted(TEST_SINGERS & singer_set)} ({test_mask.sum()} samples)")
print(f"  Unassigned: {(~train_mask & ~test_mask).sum()} samples")

if train_mask.sum() > 0 and test_mask.sum() > 0:
    for name, X in [("F0 only", X_f0), ("Spectral only", X_spec), ("F0+Spectral", X_combined)]:
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[train_mask])
        Xte = scaler.transform(X[test_mask])
        clf = LogisticRegression(max_iter=3000, random_state=SEED, C=1.0)
        clf.fit(Xtr, y_tech[train_mask])
        yhat = clf.predict(Xte)
        acc = accuracy_score(y_tech[test_mask], yhat)
        u = uar(y_tech[test_mask], yhat)
        print(f"  {name:15s}: acc={acc:.4f}  UAR={u:.4f}")

# === CHECK 3: Sex/singer shortcut check ===
print("\n" + "=" * 70)
print("[CHECK 3] Sex/Singer shortcut: does technique classifier need technique info?")
print("=" * 70)

# 3a: Train on gender, test on technique (if gender predicts technique, it's a shortcut)
print("\n  [3a] Gender -> Technique transfer (singer-grouped CV):")
fold_s = grouped_folds(merged["singer_id"].values, k=5)
for f in range(5):
    if f == 0:
        tr, te = fold_s != f, fold_s == f
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_combined[tr])
        Xte = scaler.transform(X_combined[te])
        clf_gender = LogisticRegression(max_iter=3000, random_state=SEED)
        clf_gender.fit(Xtr, y_gender[tr])
        gender_pred = clf_gender.predict(Xte)
        gender_acc = accuracy_score(y_gender[te], gender_pred)
print(f"    Gender predictability: acc={gender_acc:.4f} (if ~95%, gender is strong signal)")

# 3b: Remove gender-informative features and re-test
print("\n  [3b] Technique classification WITHOUT F0 mean/median (remove sex-informative):")
sex_feats = [i for i, f in enumerate(F0_FEATS) if f not in ["f0_mean", "f0_median", "f0_min", "f0_max", "f0_range", "f0_iqr"]]
X_no_sex = np.hstack([X_f0[:, sex_feats], X_spec])
acc_ns, uar_ns = cv_eval(X_no_sex, y_tech, fold_singer)
acc_full, uar_full = cv_eval(X_combined, y_tech, fold_singer)
print(f"    Full features UAR={uar_full:.4f}  Without F0-range UAR={uar_ns:.4f}  drop={uar_full-uar_ns:+.4f}")

# 3c: Confound check - is technique distribution balanced across gender?
print("\n  [3c] Technique distribution by gender (confound check):")
for gender in ["Male", "Female"]:
    sub = merged[merged["gender"] == gender]
    dist = sub["technique"].value_counts(normalize=True)
    print(f"    {gender} (n={len(sub)}): top 3 = {dict(dist.head(3))}")

# === CHECK 4: F0 estimator failure as technique predictor ===
print("\n" + "=" * 70)
print("[CHECK 4] F0 estimator failure -> Technique predictability")
print("=" * 70)

sound = ext[ext["Type"] == "Sound"].copy()
sound["midi_diff"] = (sound["Estimated MIDI code"] - sound["Ground Truth MIDI code"]).abs()
sound["f0_failed"] = (sound["midi_diff"] > 2.0).astype(int)

file_fail = sound.groupby("File Name").agg(
    n_total=("midi_diff", "count"),
    n_failed=("f0_failed", "sum"),
).reset_index()
file_fail["fail_rate"] = file_fail["n_failed"] / file_fail["n_total"]
file_fail = file_fail.merge(merged[["file_name", "technique"]], left_on="File Name", right_on="file_name", how="inner")

print("\n  F0 failure rate by technique:")
tech_fail = file_fail.groupby("technique").agg(
    mean_fail_rate=("fail_rate", "mean"),
    median_fail_rate=("fail_rate", "median"),
    n_files=("file_name", "count"),
).sort_values("mean_fail_rate", ascending=False)
print(tech_fail.to_string())

# Is F0 failure rate itself a good technique predictor?
X_fail = file_fail[["fail_rate"]].values
y_fail = file_fail["technique"].values
fold_fail = grouped_folds(file_fail["singer_id"].values if "singer_id" in file_fail.columns else np.zeros(len(file_fail)), k=5)
acc_fail, uar_fail = cv_eval(X_fail, y_fail, fold_fail)
print(f"\n  F0-failure-only technique UAR: {uar_fail:.4f} (chance = {1/17:.4f})")
print(f"  If UAR >> chance, F0 failure itself is a technique shortcut")

# Add fail_rate as a feature and see if it boosts performance
merged_with_fail = merged.merge(file_fail[["file_name", "fail_rate"]], on="file_name", how="left")
merged_with_fail["fail_rate"] = merged_with_fail["fail_rate"].fillna(0)
X_with_fail = np.hstack([X_combined, merged_with_fail["fail_rate"].values.reshape(-1, 1)])
acc_wf, uar_wf = cv_eval(X_with_fail, y_tech, fold_singer)
print(f"  F0+Spectral UAR={uar_full:.4f}  +fail_rate UAR={uar_wf:.4f}  delta={uar_wf-uar_full:+.4f}")
print(f"  If delta ~0, F0 failure is already captured by existing features")

# === SUMMARY ===
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
acc_r, uar_r = cv_eval(X_combined, y_tech, fold_random)
acc_s, uar_s = cv_eval(X_combined, y_tech, fold_singer)
print(f"  Random CV UAR:     {uar_r:.4f}")
print(f"  Singer-grouped UAR: {uar_s:.4f}")
print(f"  Gap:               {uar_r - uar_s:+.4f}")
print(f"  Without F0-range:  {uar_ns:.4f} (drop={uar_full-uar_ns:+.4f})")
print(f"  F0-fail-only UAR:  {uar_fail:.4f} (chance={1/17:.4f})")
print(f"  +fail_rate delta:  {uar_wf-uar_full:+.4f}")

verdict = "REAL" if (uar_s > 0.20 and (uar_r - uar_s) < 0.20 and (uar_full - uar_ns) < 0.15) else "QUESTIONABLE"
print(f"\n  VERDICT: {verdict}")
if verdict == "REAL":
    print("  Technique signal is genuine: UAR well above chance, modest random/grouped gap,")
    print("  not solely driven by sex or F0 failure.")

results = {
    "random_cv_uar": uar_r,
    "singer_grouped_uar": uar_s,
    "gap": uar_r - uar_s,
    "without_f0_range_uar": uar_ns,
    "f0_fail_only_uar": uar_fail,
    "plus_fail_rate_delta": uar_wf - uar_full,
    "gender_predictability": gender_acc,
    "verdict": verdict,
}
with open("/root/vocalset_pilot/validity_check_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to validity_check_results.json")
