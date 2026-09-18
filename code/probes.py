import numpy as np
import sklearn as sk

def grouped_folds(groups, k=5, seed=20250911):
    rng = np.random.RandomState(seed)
    unique = sorted(set(groups))
    order = rng.permutation(len(unique))
    fold_of = {unique[order[i]]: i % k for i in range(len(unique))}
    fold = []
    for g in groups:
        fold.append(fold_of[g])
    return np.array(fold)

def plain_folds(n, k=5, seed=20250911):
    rng = np.random.RandomState(seed)
    fold = np.arange(n) % k
    fold[rng.permutation(n)] = fold.copy()
    return fold

def uar(y_true, y_pred):
    recalls = []
    for c in set(y_true):
        mask = y_true == c
        if mask.sum() == 0:
            continue
        recalls.append((y_pred[mask] == c).mean())
    return float(np.mean(recalls))

def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra = (ra - ra.mean()) / (ra.std() + 1e-8)
    rb = (rb - rb.mean()) / (rb.std() + 1e-8)
    return float(np.mean(ra * rb))

def loudness_normalize(x, target_db):
    current = 20.0 * np.log10(np.sqrt(np.mean(x * x)) + 1e-8)
    return x * (10 ** ((target_db - current) / 20))

def probe_task(X, y, fold, classifier):
    uars = []
    for f in sorted(set(fold)):
        tr = fold != f
        te = fold == f
        mu = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0) + 1e-8
        Xtr = (X[tr] - mu) / sd
        Xte = (X[te] - mu) / sd
        clf = classifier
        clf.fit(Xtr, y[tr])
        yhat = clf.predict(Xte)
        uars.append(uar(y[te], yhat))
    return float(np.mean(uars))

def aria_identity_probe(X, aria, recording):
    fold = grouped_folds(recording, k=5, seed=20250911)
    return probe_task(X, aria, fold, sk.ensemble.LogisticRegression())

def recording_identity_probe(X, rec):
    fold = plain_folds(len(X), k=5, seed=20250911)
    return probe_task(X, rec, fold, sk.ensemble.SVC())

def nuisance_only_probe(X_nuisance, y, fold):
    return probe_task(X_nuisance, y, fold, sk.ensemble.LogisticRegression())

def block_ablation(blocks, y, fold):
    out = {}
    for name in sorted(blocks.keys()):
        out[name] = probe_task(blocks[name], y, fold, sk.ensemble.LogisticRegression())
    return out

def normalization_robustness(X_raw, X_norm, y, fold):
    m_raw = probe_task(X_raw, y, fold, sk.ensemble.LogisticRegression())
    m_norm = probe_task(X_norm, y, fold, sk.ensemble.LogisticRegression())
    return {"uar_raw": m_raw, "uar_norm": m_norm, "delta": m_norm - m_raw}
