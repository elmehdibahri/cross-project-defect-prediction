"""Step 2: commit-level (just-in-time) cross-project defect prediction on ApacheJIT,
using the expert change metrics only.

Protocol (per target project)
-----------------------------
* Test set: the target's LAST 30% of commits by author date.
* Cross-project training data: every commit from the OTHER projects authored before
  the test period starts (no information from the future).
* Within-project reference (WPDP): the target's own first 70% of commits.
All methods are scored on exactly the same test commits.

Data note: in ApacheJIT every commit labelled `apache/hadoop` is clean, while all
bug-inducing Hadoop commits are labelled `apache/hadoop-hdfs` or `apache/hadoop-mapreduce`.
The three labels are merged into one project, `hadoop`, before analysis.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from cpdp import _logstd, _zscore, cliffs_delta, delta_size, evaluate, make_clf  # noqa: F401

FEATURES = ["la", "ld", "nf", "nd", "ns", "ent", "ndev", "age", "nuc", "aexp", "arexp", "asexp", "fix"]
TEST_SHARE = 0.30


def load_apachejit(folder: str) -> pd.DataFrame:
    cols = ["commit_id", "project", "buggy", "author_date", "year"] + FEATURES
    files = sorted(glob.glob(os.path.join(folder, "part-*.parquet")))
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    df = df.drop_duplicates("commit_id")
    df["project"] = df["project"].str.replace("apache/", "", regex=False)
    df.loc[df.project.str.startswith("hadoop"), "project"] = "hadoop"
    df["fix"] = df["fix"].astype(int)
    df["buggy"] = df["buggy"].astype(int)
    df["churn"] = df["la"] + df["ld"]
    return df.sort_values("author_date").reset_index(drop=True)


def describe(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("project").agg(commits=("buggy", "size"), buggy=("buggy", "sum"),
                                  first_year=("year", "min"), last_year=("year", "max"))
    g["buggy_%"] = (100 * g.buggy / g.commits).round(1)
    return g.reset_index()


def split_target(df: pd.DataFrame, target: str):
    t = df[df.project == target].sort_values("author_date")
    cut = int(len(t) * (1 - TEST_SHARE))
    history, test = t.iloc[:cut], t.iloc[cut:]
    start = test.author_date.min()
    source = df[(df.project != target) & (df.author_date < start)]
    return source, history, test


def _xy(d):
    return d[FEATURES].astype(float).values, d["buggy"].values


def _fit(kind, seed, Xs, ys, Xt):
    clf = make_clf(kind, seed).fit(Xs, ys)
    p = clf.predict_proba(Xt)[:, 1]
    return p, (p >= 0.5).astype(int)


def _logstd_by_project(d: pd.DataFrame) -> np.ndarray:
    out = np.empty((len(d), len(FEATURES)))
    for _, idx in d.groupby("project").indices.items():
        out[idx] = _logstd(d.iloc[idx][FEATURES].astype(float).values)
    return out


def run(df: pd.DataFrame, seeds=(0, 1, 2), learners=("LR", "RF"), log=print) -> pd.DataFrame:
    rows = []
    for target in sorted(df.project.unique()):
        source, history, test = split_target(df, target)
        source = source.reset_index(drop=True)
        Xt, yt = _xy(test)
        loc = test["churn"].values.astype(float)
        if yt.min() == yt.max():
            log(f"skip {target}: single class in test")
            continue
        base = {"target": target, "n_source": len(source), "n_test": len(test), "test_buggy_%": 100 * yt.mean()}

        churn = test["churn"].values.astype(float)
        down = pd.Series(churn).rank(pct=True).values
        rows.append({**base, "method": "ManualDown", "learner": "-", "seed": 0,
                     **evaluate(yt, down, (churn >= np.median(churn)).astype(int), loc, effort_score=down)})
        up = pd.Series(-churn).rank(pct=True).values
        rows.append({**base, "method": "ManualUp", "learner": "-", "seed": 0,
                     **evaluate(yt, up, (churn <= np.median(churn)).astype(int), loc, effort_score=up)})

        Xs, ys = _xy(source)
        mu, sd = Xs.mean(0), Xs.std(0)
        Ls = _logstd_by_project(source)
        Lt = _logstd(Xt)
        nn_idx = np.unique(NearestNeighbors(n_neighbors=10).fit(Ls).kneighbors(Lt, return_distance=False).ravel())
        Xh, yh = _xy(history)

        for kind in learners:
            for seed in (seeds if kind == "RF" else (0,)):
                for label, (A, ya, B) in {
                    "Naive": (_zscore(Xs, mu, sd), ys, _zscore(Xt, mu, sd)),
                    "LogStd": (Ls, ys, Lt),
                    "NNFilter": (Ls[nn_idx], ys[nn_idx], Lt),
                }.items():
                    p, pred = _fit(kind, seed, A, ya, B)
                    rows.append({**base, "method": label, "learner": kind, "seed": seed,
                                 **evaluate(yt, p, pred, loc)})
                if yh.min() != yh.max():
                    p, pred = _fit(kind, seed, _logstd(Xh), yh, _zscore(np.log1p(np.clip(Xt, 0, None)),
                                                                        np.log1p(np.clip(Xh, 0, None)).mean(0),
                                                                        np.log1p(np.clip(Xh, 0, None)).std(0)))
                    rows.append({**base, "method": "WPDP (reference)", "learner": kind, "seed": seed,
                                 **evaluate(yt, p, pred, loc)})
        log(f"{target}: done (source {len(source):,}, NN-filter kept {len(nn_idx):,}, test {len(test):,})")
    return pd.DataFrame(rows)
