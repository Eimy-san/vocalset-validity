import json, os, glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

# External validation on GTSinger: utterance-level detection of breathy and
# vibrato (technique group vs control group of the same songs), under
# singer-disjoint CV, cross-lingual transfer, and random-utterance reference.
# Plus a singer-ID probe (folds grouped by song).

SEED = 20250911
BASE = "/root/autodl-tmp/gtsinger"

labels = pd.read_csv(f"{BASE}/gtsinger_labels.csv")
print(f"labels: {len(labels)} utterances", flush=True)
print(labels.groupby(["technique_song", "group"]).size().to_string(), flush=True)


def uar(y_true, y_pred):
    rec = []
    for c in set(y_true):
        mask = y_true == c
        if mask.sum() == 0:
            continue
        rec.append((y_pred[mask] == c).mean())
    return float(np.mean(rec))


def grouped_folds(groups, k=5, seed=SEED):
    rng = np.random.RandomState(seed)
    unique = sorted(set(groups))
    order = rng.permutation(len(unique))
    fold_of = {unique[order[i]]: i % k for i in range(len(unique))}
    return np.array([fold_of[g] for g in groups])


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


results = {"n_utterances": int(len(labels))}

feat_sets = {}
for path in sorted(glob.glob(f"{BASE}/features/gts_*_stats.csv")):
    short = os.path.basename(path).replace("gts_", "").replace("_stats.csv", "")
    df = pd.read_csv(path)
    meta_cols = ["item_name", "language", "singer_id", "technique_song", "group"]
    cols = [c for c in df.columns if c.startswith("stat_")]
    m = labels.merge(
        df[meta_cols + cols],
        on=["item_name", "language", "singer_id", "technique_song", "group"],
        how="inner",
    )
    feat_sets[short] = (m[cols].fillna(0).values.astype(np.float64), m)
    print(f"loaded {short}: {len(m)} rows x {len(cols)} dims", flush=True)
results["checkpoints"] = list(feat_sets.keys())

for short, (X, m) in feat_sets.items():
    y_tech = m["technique_song"].values
    y_group = m["group"].values
    singers = m["singer_id"].values
    langs = m["language"].values
    songs = m["song"].values
    res_ckpt = {}
    for target in ["Breathy", "Vibrato"]:
        pos = (y_tech == target) & (y_group == f"{target}_Group")
        neg = (y_tech == target) & (y_group == "Control_Group")
        keep = pos | neg
        Xt = X[keep]
        yt = np.where(y_group[keep] == f"{target}_Group", 1, 0)
        singer_t = singers[keep]
        lang_t = langs[keep]
        n_pos, n_neg = int(pos.sum()), int(neg.sum())
        entry = {"n_pos": n_pos, "n_neg": n_neg}
        # 1) singer-grouped 5-fold CV
        for clf_name in ("logreg",):
            fold = grouped_folds(singer_t)
            uars, per_class = [], {"neg": [], "pos": []}
            for f in range(5):
                tr, te = fold != f, fold == f
                if te.sum() == 0 or tr.sum() == 0:
                    print(
                        f"  DEBUG {short} {target} {clf_name} fold{f} "
                        f"te={int(te.sum())} tr={int(tr.sum())} "
                        f"uniq_singers={len(set(singer_t))}",
                        flush=True,
                    )
                yp = fit_predict(Xt[tr], yt[tr], Xt[te], clf_name, SEED)
                uars.append(uar(yt[te], yp))
                per_class["neg"].append(float((yp[yt[te] == 0] == 0).mean()))
                per_class["pos"].append(float((yp[yt[te] == 1] == 1).mean()))
            entry[f"cv_{clf_name}"] = {
                "mean_uar": float(np.mean(uars)),
                "folds": [float(u) for u in uars],
                "recall_neg": float(np.mean(per_class["neg"])),
                "recall_pos": float(np.mean(per_class["pos"])),
            }
        # 2) cross-lingual transfer (both directions)
        for tr_langs, te_langs, tag in [
            (["EN", "IT"], ["JA", "KO"], "eu2as"),
            (["JA", "KO"], ["EN", "IT"], "as2eu"),
        ]:
            tr, te = np.isin(lang_t, tr_langs), np.isin(lang_t, te_langs)
            if tr.sum() > 50 and te.sum() > 50:
                yp = fit_predict(Xt[tr], yt[tr], Xt[te], "logreg", SEED)
                u = uar(yt[te], yp)
                entry[f"xlang_{tag}_logreg"] = {
                    "uar": u,
                    "recall_neg": float((yp[yt[te] == 0] == 0).mean()),
                    "recall_pos": float((yp[yt[te] == 1] == 1).mean()),
                    "n_train": int(tr.sum()),
                    "n_test": int(te.sum()),
                }
        res_ckpt[target] = entry
        print(
            f"  {short:18s} {target:8s} cv-logreg={entry['cv_logreg']['mean_uar']:.4f} "
            f"eu2as={entry.get('xlang_eu2as_logreg', {}).get('uar', float('nan')):.4f} "
            f"as2eu={entry.get('xlang_as2eu_logreg', {}).get('uar', float('nan')):.4f} "
            f"(pos={n_pos}, neg={n_neg})",
            flush=True,
        )
    # 3) random-utterance reference CV (in-domain ceiling, logreg only)
    for target in ["Breathy", "Vibrato"]:
        pos = (y_tech == target) & (y_group == f"{target}_Group")
        neg = (y_tech == target) & (y_group == "Control_Group")
        keep = pos | neg
        Xt, yt = X[keep], np.where(y_group[keep] == f"{target}_Group", 1, 0)
        fold = grouped_folds(np.arange(len(yt)).astype(str))
        uars = []
        for f in range(5):
            tr, te = fold != f, fold == f
            yp = fit_predict(Xt[tr], yt[tr], Xt[te], "logreg", SEED)
            uars.append(uar(yt[te], yp))
        res_ckpt[target]["random_utt_logreg"] = {
            "mean_uar": float(np.mean(uars)),
            "folds": [float(u) for u in uars],
        }
    # 4) singer-ID probe (folds grouped by song, logreg)
    fold = grouped_folds(songs)
    uars = []
    for f in range(5):
        tr, te = fold != f, fold == f
        yp = fit_predict(X[tr], singers[tr], X[te], "logreg", SEED)
        uars.append(uar(singers[te], yp))
    res_ckpt["singerid_logreg"] = {
        "mean_uar": float(np.mean(uars)),
        "folds": [float(u) for u in uars],
    }
    print(
        f"  {short:18s} singerID={res_ckpt['singerid_logreg']['mean_uar']:.4f}",
        flush=True,
    )
    # 5) permutation control (logreg, singer-grouped folds, 200 perms)
    if short == "mert-v1-95m":
        for target in ["Breathy", "Vibrato"]:
            pos = (y_tech == target) & (y_group == f"{target}_Group")
            neg = (y_tech == target) & (y_group == "Control_Group")
            keep = pos | neg
            Xt = X[keep]
            yt = np.where(y_group[keep] == f"{target}_Group", 1, 0)
            singer_t = singers[keep]
            pfold = grouped_folds(singer_t)
            real = []
            for f in range(5):
                tr, te = pfold != f, pfold == f
                yp = fit_predict(Xt[tr], yt[tr], Xt[te], "logreg", SEED)
                real.append(uar(yt[te], yp))
            real_mean = float(np.mean(real))
            rng = np.random.RandomState(777)
            perm_max, perm_uars = -1.0, []
            for p in range(200):
                yp_label = rng.permutation(yt)
                pu = []
                for f in range(5):
                    tr, te = pfold != f, pfold == f
                    yp = fit_predict(Xt[tr], yp_label[tr], Xt[te], "logreg", SEED)
                    pu.append(uar(yp_label[te], yp))
                pu = float(np.mean(pu))
                perm_uars.append(pu)
                perm_max = max(perm_max, pu)
            res_ckpt[f"permutation_{target}"] = {
                "real_uar": real_mean,
                "perm_max": perm_max,
                "perm_mean": float(np.mean(perm_uars)),
                "p_value": float(np.mean(np.array(perm_uars) >= real_mean)),
            }
        print(f"  {short:18s} permutation controls done", flush=True)
    results[short] = res_ckpt

with open(f"{BASE}/gtsinger_results.json", "w") as fo:
    json.dump(results, fo, indent=2)
print("\nSaved gtsinger_results.json", flush=True)
