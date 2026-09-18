import numpy as np
import pandas as pd
import scipy as sp
import json

EPS = 1e-8

def uar(y_true, y_pred):
    recalls = []
    for c in set(y_true):
        mask = y_true == c
        if mask.sum() == 0:
            continue
        recalls.append((y_pred[mask] == c).mean())
    return float(np.mean(recalls))

def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.array(y_true, dtype=float) - np.array(y_pred, dtype=float))))

def qwk(y_true, y_pred, k):
    O = np.zeros(k * k)
    for a, b in zip(np.array(y_true, dtype=int), np.array(y_pred, dtype=int)):
        O[a * k + b] += 1.0
    O = O / O.sum()
    w = np.array([[float((a - b) ** 2) for b in range(k)] for a in range(k)])
    marg_a = np.sum(O, axis=1)
    marg_b = np.sum(O, axis=0)
    E = np.outer(marg_a, marg_b)
    return float(1.0 - np.sum(w * O) / (np.sum(w * E) + EPS))

def adjacent_error_ratio(y_true, y_pred, k):
    errs = np.abs(np.array(y_true, dtype=int) - np.array(y_pred, dtype=int))
    errs = errs[errs > 0]
    if len(errs) == 0:
        return np.nan
    return float(np.mean(errs >= 2))

def ece(probs, y_true, bins=10):
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    correct = (pred == y_true)
    n = len(y_true)
    e = 0.0
    for b in range(bins):
        mask = (conf > b / bins) & (conf <= (b + 1) / bins)
        if mask.sum() == 0:
            continue
        e += float(mask.sum()) / n * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(e)

def standardize(Xtr, Xte):
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0) + EPS
    return (Xtr - mu) / sd, (Xte - mu) / sd

def make_design(X):
    return np.column_stack([np.ones(len(X)), X])

def theta_from_raw(raw, k):
    d = np.exp(raw)
    theta = np.cumsum(d) - np.sum(d) / 2
    return theta

def pk_from_P(P, k):
    parts = [P[:, 0]]
    if k > 2:
        parts.append(P[:, 1:] - P[:, :-1])
    parts.append(np.column_stack([np.ones(P.shape[0]) - P[:, -1]]))
    pk = np.column_stack([c for c in parts if c.size > 0])
    return pk

def fit_cumulative_link(X, y, k, l2=1e-3, maxiter=3000):
    Xd = make_design(X)
    p = Xd.shape[1]
    k = int(max(k, 2))

    def loss(v):
        w = v[:p]
        theta = theta_from_raw(v[p:], k)
        eta = Xd @ w
        P = 1.0 / (1.0 + np.exp(-(np.tile(theta, (len(X), 1)) - eta.reshape(-1, 1))))
        pk = pk_from_P(P, k)
        pk = np.clip(pk, 1e-10, 1)
        pk = pk / np.sum(pk, axis=1).reshape(-1, 1)
        loss = -np.mean(np.log(pk[np.arange(len(y)), np.array(y, dtype=int)]))
        loss += l2 * np.sum(w[1:] ** 2)
        return loss

    v0 = np.zeros(p + (k - 1))
    res = sp.optimize.minimize(loss, v0, method="Nelder-Mead")
    return res.x

def predict_probs(X, v, k):
    Xd = make_design(X)
    p = Xd.shape[1]
    w = v[:p]
    theta = theta_from_raw(v[p:], k)
    eta = Xd @ w
    P = 1.0 / (1.0 + np.exp(-(np.tile(theta, (len(X), 1)) - eta.reshape(-1, 1))))
    pk = pk_from_P(P, k)
    return pk / np.sum(pk, axis=1).reshape(-1, 1)

def y_pred_from_probs(probs):
    return np.argmax(probs, axis=1)

def cluster_bootstrap_ci(values_by_group, seed=20250911, boots=200):
    rng = np.random.RandomState(seed)
    vals = np.array(values_by_group, dtype=float)
    means = []
    for _ in range(boots):
        sample = rng.choice(len(vals), len(vals))
        means.append(np.mean(vals[sample]))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

if __name__ == "__main__":
    rng = np.random.RandomState(20250911)
    X = rng.normal(size=(300, 4))
    y = (X[:, 0] + rng.normal(scale=0.3, size=300) > 0).astype(int)
    Xtr, ytr = X[:250], y[:250]
    Xte, yte = X[250:], y[250:]
    Xtr_s, Xte_s = standardize(Xtr, Xte)
    v = fit_cumulative_link(Xtr_s, ytr, 2)
    probs = predict_probs(Xte_s, v, 2)
    print("self-test uar:", round(uar(yte, y_pred_from_probs(probs)), 3), "ece:", round(ece(probs, yte), 3))
