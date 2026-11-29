"""Step 1: classic cross-project defect prediction (CPDP) on NASA and PROMISE.

All methods follow the same leave-one-project-out protocol: for each target
project, train on every other project of the same family and test on the target.

Methods
-------
ManualDown  unsupervised baseline: largest modules are most defect-prone (Zhou et al., 2018)
ManualUp    unsupervised effort-aware baseline: smallest modules first (Yang et al., 2016)
Naive       pool all source projects, z-score with pooled source statistics
LogStd      log(x+1), then standardise each project with its own statistics
            (data transformation family; see Herbold, Trautsch and Grabowski, 2018)
NNFilter    LogStd + keep the 10 nearest source neighbours of every target instance
            (Turhan et al., 2009)
TCA+        Transfer Component Analysis with rule-based normalisation (Nam, Pan and Kim, 2013)
WPDP        within-project reference: stratified 5-fold CV on the target itself
"""
from __future__ import annotations

import glob
import os
import warnings

import numpy as np
import pandas as pd
from scipy.io import arff
from scipy.linalg import eigh
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- data

# PROMISE selection rule: latest release of each open-source project with at
# least 100 classes and a defect ratio between 5% and 70%.
PROMISE_RELEASES = ["ant-1.7", "camel-1.6", "ivy-2.0", "jedit-4.2", "log4j-1.1", "lucene-2.4",
                    "poi-3.0", "synapse-1.2", "tomcat", "velocity-1.6", "xalan-2.6", "xerces-1.3"]


def load_nasa(folder: str) -> dict[str, dict]:
    """Cleaned NASA MDP (Shepperd et al. D'), restricted to the metrics all projects share."""
    raw = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.arff"))):
        df = pd.DataFrame(arff.loadarff(f)[0])
        if df.empty:          # KC4 is empty after cleaning
            continue
        label = df.columns[-1]
        y = (df[label].astype(str).str.strip("b'") == "Y").astype(int).values
        raw[os.path.basename(f)[:-5]] = (df.drop(columns=[label]), y)
    common = sorted(set.intersection(*(set(x.columns) for x, _ in raw.values())))
    return {name: {"X": x[common].astype(float).values, "y": y,
                   "loc": x["LOC_TOTAL"].astype(float).values, "features": common}
            for name, (x, y) in raw.items()}


def load_promise(folder: str, releases=PROMISE_RELEASES) -> dict[str, dict]:
    """PROMISE (Jureczko and Madeyski, 2010): 20 CK/OO metrics, defective = bug > 0."""
    out = {}
    for r in releases:
        df = pd.read_csv(os.path.join(folder, r + ".csv"))
        feats = [c for c in df.columns if c not in ("name", "version", "name.1", "bug")]
        out[r] = {"X": df[feats].astype(float).values, "y": (df["bug"] > 0).astype(int).values,
                  "loc": df["loc"].astype(float).values, "features": feats}
    return out


def describe(family: dict) -> pd.DataFrame:
    return pd.DataFrame([{"project": k, "modules": len(v["y"]), "defective": int(v["y"].sum()),
                          "defect_%": round(100 * v["y"].mean(), 1), "features": v["X"].shape[1]}
                         for k, v in family.items()])

# --------------------------------------------------------------------------- metrics


def recall_at_effort(y, score, loc, effort=0.2):
    """Share of defects found when inspecting the top-ranked modules up to `effort` of total LOC."""
    order = np.argsort(-score, kind="stable")
    cum = np.cumsum(loc[order]) / max(loc.sum(), 1)
    k = np.searchsorted(cum, effort, side="right")
    return y[order][:k].sum() / max(y.sum(), 1)


def evaluate(y, prob, pred, loc, effort_score=None) -> dict:
    """effort_score ranks modules for the effort-aware measure; by default predicted risk per line
    (prob / LOC), the usual choice for effort-aware evaluation (Kamei et al., 2013)."""
    if effort_score is None:
        effort_score = prob / (loc + 1)
    tn = ((pred == 0) & (y == 0)).sum()
    fp = ((pred == 1) & (y == 0)).sum()
    return {"AUC": roc_auc_score(y, prob),
            "MCC": matthews_corrcoef(y, pred),
            "F1": f1_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "PF": fp / max(fp + tn, 1),
            "Recall@20%": recall_at_effort(y, effort_score, loc)}

# --------------------------------------------------------------------------- learners


def make_clf(kind: str, seed: int):
    if kind == "LR":
        return LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=seed)


def _fit_predict(kind, seed, Xs, ys, Xt):
    clf = make_clf(kind, seed).fit(Xs, ys)
    prob = clf.predict_proba(Xt)[:, 1]
    return prob, (prob >= 0.5).astype(int)


def _zscore(X, mu=None, sd=None):
    mu = X.mean(0) if mu is None else mu
    sd = X.std(0) if sd is None else sd
    return (X - mu) / np.where(sd == 0, 1, sd)


def _logstd(X):
    return _zscore(np.log1p(np.clip(X, 0, None)))

# --------------------------------------------------------------------------- methods


def manual(target, direction="down"):
    loc = target["loc"]
    score = loc if direction == "down" else 1.0 / (loc + 1)
    pred = (loc >= np.median(loc)).astype(int) if direction == "down" else (loc <= np.median(loc)).astype(int)
    rank = pd.Series(score).rank(pct=True).values   # monotone score in [0,1] for AUC/ranking
    return rank, pred


def naive(src, target, kind, seed):
    Xs = np.vstack([p["X"] for p in src]); ys = np.concatenate([p["y"] for p in src])
    mu, sd = Xs.mean(0), Xs.std(0)
    return _fit_predict(kind, seed, _zscore(Xs, mu, sd), ys, _zscore(target["X"], mu, sd))


def logstd(src, target, kind, seed):
    Xs = np.vstack([_logstd(p["X"]) for p in src]); ys = np.concatenate([p["y"] for p in src])
    return _fit_predict(kind, seed, Xs, ys, _logstd(target["X"]))


def nn_filter(src, target, kind, seed, k=10):
    Xs = np.vstack([_logstd(p["X"]) for p in src]); ys = np.concatenate([p["y"] for p in src])
    Xt = _logstd(target["X"])
    idx = NearestNeighbors(n_neighbors=k).fit(Xs).kneighbors(Xt, return_distance=False)
    keep = np.unique(idx.ravel())
    if ys[keep].min() == ys[keep].max():          # filter kept a single class: fall back to all data
        keep = np.arange(len(ys))
    return _fit_predict(kind, seed, Xs[keep], ys[keep], Xt)

# ---- TCA+ ------------------------------------------------------------------


def _dcv(X, rng, max_n=500):
    """Data characteristic vector: stats of pairwise Euclidean distances (Nam, Pan and Kim, 2013)."""
    if len(X) > max_n:
        X = X[rng.choice(len(X), max_n, replace=False)]
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))[np.triu_indices(len(X), 1)]
    return {"mean": d.mean(), "median": np.median(d), "min": d.min(), "max": d.max(), "std": d.std()}


def _level(s, t):
    """Nominal similarity of a target value t to a source value s."""
    r = t / s if s else np.inf
    for cut, name in [(0.4, "MUCH_LESS"), (0.7, "LESS"), (0.9, "SLIGHTLY_LESS"), (1.1, "SAME"),
                      (1.3, "SLIGHTLY_MORE"), (1.6, "MORE")]:
        if r < cut:
            return name
    return "MUCH_MORE"


def choose_normalisation(Xs, Xt, rng):
    """Rule-based normalisation choice of TCA+ (simplified from Nam, Pan and Kim, 2013)."""
    ds, dt = _dcv(Xs, rng), _dcv(Xt, rng)
    lv = {k: _level(ds[k], dt[k]) for k in ds}
    ns, nt = len(Xs), len(Xt)
    if lv["mean"] == "SAME" and lv["std"] == "SAME":
        return "NoN"
    if lv["min"] in ("MUCH_LESS", "MUCH_MORE") and lv["max"] in ("MUCH_LESS", "MUCH_MORE") \
            and _level(ns, nt) in ("MUCH_LESS", "MUCH_MORE"):
        return "N1"                                   # min-max
    if (lv["std"] == "MUCH_MORE" and nt < ns) or (lv["std"] == "MUCH_LESS" and nt > ns):
        return "N3"                                   # z-score with source statistics
    if (lv["std"] == "MUCH_MORE" and nt > ns) or (lv["std"] == "MUCH_LESS" and nt < ns):
        return "N4"                                   # z-score with target statistics
    return "N2"                                       # z-score each with its own statistics


def _normalise(Xs, Xt, how):
    if how == "NoN":
        return Xs, Xt
    if how == "N1":
        f = lambda X: (X - X.min(0)) / np.where(np.ptp(X, 0) == 0, 1, np.ptp(X, 0))
        return f(Xs), f(Xt)
    if how == "N3":
        return _zscore(Xs), _zscore(Xt, Xs.mean(0), Xs.std(0))
    if how == "N4":
        return _zscore(Xs, Xt.mean(0), Xt.std(0)), _zscore(Xt)
    return _zscore(Xs), _zscore(Xt)


def tca_fit(Xs, Xt, dim=5, mu=1.0):
    """Linear-kernel TCA (Pan et al., 2011). Returns a projection usable on new rows."""
    X = np.vstack([Xs, Xt]); ns, nt = len(Xs), len(Xt); n = ns + nt
    K = X @ X.T
    e = np.vstack([np.full((ns, 1), 1 / ns), np.full((nt, 1), -1 / nt)])
    L = e @ e.T
    H = np.eye(n) - np.ones((n, n)) / n
    A = K @ L @ K + mu * np.eye(n)
    B = K @ H @ K + 1e-6 * np.eye(n)
    # maximise variance (B) relative to distribution distance (A): leading eigenvectors of A^-1 B
    vals, vecs = eigh(B, A)
    W = vecs[:, np.argsort(vals)[::-1][:dim]]
    return lambda Xnew: (Xnew @ X.T) @ W


def tca_plus(src, target, kind, seed, max_fit=800, dim=5):
    rng = np.random.default_rng(seed)
    Xs = np.vstack([p["X"] for p in src]); ys = np.concatenate([p["y"] for p in src])
    Xt = target["X"]
    how = choose_normalisation(Xs, Xt, rng)
    Xs_n, Xt_n = _normalise(Xs, Xt, how)
    # kernel methods are O(n^2): fit the projection on stratified subsamples
    s_idx = _stratified_sample(ys, max_fit, rng)
    t_idx = rng.choice(len(Xt_n), min(max_fit, len(Xt_n)), replace=False)
    project = tca_fit(Xs_n[s_idx], Xt_n[t_idx], dim=dim)
    Zs, Zt = project(Xs_n[s_idx]), project(Xt_n)
    mu, sd = Zs.mean(0), Zs.std(0)
    prob, pred = _fit_predict(kind, seed, _zscore(Zs, mu, sd), ys[s_idx], _zscore(Zt, mu, sd))
    return prob, pred, how


def _stratified_sample(y, n, rng):
    if len(y) <= n:
        return np.arange(len(y))
    idx = []
    for c in (0, 1):
        pool = np.flatnonzero(y == c)
        idx.append(rng.choice(pool, max(1, int(round(n * len(pool) / len(y)))), replace=False))
    return np.concatenate(idx)


def wpdp(target, kind, seed, folds=5):
    X, y = _logstd(target["X"]), target["y"]
    prob = np.zeros(len(y))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        prob[te] = make_clf(kind, seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return prob, (prob >= 0.5).astype(int)

# --------------------------------------------------------------------------- experiment


def run_family(family: dict, family_name: str, seeds=(0, 1, 2, 3, 4), learners=("LR", "RF"), log=print):
    rows = []
    names = list(family)
    for t in names:
        target = family[t]
        src = [family[s] for s in names if s != t]
        y, loc = target["y"], target["loc"]
        for direction, label in (("down", "ManualDown"), ("up", "ManualUp")):
            prob, pred = manual(target, direction)
            rows.append({"family": family_name, "target": t, "method": label, "learner": "-", "seed": 0,
                         **evaluate(y, prob, pred, loc, effort_score=prob)})
        for kind in learners:
            for seed in seeds:
                for label, fn in (("Naive", naive), ("LogStd", logstd), ("NNFilter", nn_filter)):
                    prob, pred = fn(src, target, kind, seed)
                    rows.append({"family": family_name, "target": t, "method": label, "learner": kind,
                                 "seed": seed, **evaluate(y, prob, pred, loc)})
                prob, pred, how = tca_plus(src, target, kind, seed)
                rows.append({"family": family_name, "target": t, "method": "TCA+", "learner": kind,
                             "seed": seed, "norm": how, **evaluate(y, prob, pred, loc)})
                prob, pred = wpdp(target, kind, seed)
                rows.append({"family": family_name, "target": t, "method": "WPDP (reference)", "learner": kind,
                             "seed": seed, **evaluate(y, prob, pred, loc)})
        log(f"{family_name}: {t} done")
    return pd.DataFrame(rows)

# --------------------------------------------------------------------------- statistics


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum(); lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def delta_size(d):
    d = abs(d)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"
