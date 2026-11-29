"""Step 3: do CodeBERT features of the code change add anything to the expert metrics,
in the same time-aware cross-project protocol as Step 2?

Embeddings come from notebook 03a (run on a GPU): frozen microsoft/codebert-base,
mean-pooled over the commit message + added lines + deleted lines (512 tokens max).

Feature sets compared on identical splits
  Expert    LogStd expert metrics (Step 2's best setup)
  Semantic  CodeBERT embedding, reduced with PCA fitted on the source data only
  Fused     Expert + Semantic side by side
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from cpdp import _logstd, evaluate, make_clf
from jit_cpdp import FEATURES, _logstd_by_project, split_target

# ------------------------------------------------------------------ text for CodeBERT


def commit_text(message: str, changes_json: str, java_only: bool = True):
    """Return (message, code) strings in the JIT-Fine style input."""
    files = json.loads(changes_json) if isinstance(changes_json, str) else []
    if java_only and any(f["file"].endswith(".java") for f in files):
        files = [f for f in files if f["file"].endswith(".java")]
    added = " ".join(l.strip() for f in files for l in f.get("added", []))
    deleted = " ".join(l.strip() for f in files for l in f.get("deleted", []))
    msg = re.sub(r"(git-svn-id:.*|Signed-off-by:.*|Change-Id:.*)", " ", str(message or ""))
    msg = " ".join(msg.split())
    return msg, f"[ADD] {added} [DEL] {deleted}"

# ------------------------------------------------------------------ experiment


def load_embeddings(npy_path: str, ids_path: str) -> pd.DataFrame:
    emb = np.load(npy_path).astype(np.float32)
    ids = pd.read_csv(ids_path)["commit_id"].values
    return pd.DataFrame({"commit_id": ids, "row": np.arange(len(ids))}), emb


def _clf(kind, seed, rf_trees):
    clf = make_clf(kind, seed)
    if kind == "RF":
        clf.set_params(n_estimators=rf_trees)
    return clf


def run(df: pd.DataFrame, index: pd.DataFrame, emb: np.ndarray, n_components=32,
        seeds=(0,), learners=("LR", "RF"), rf_trees=100, log=print) -> pd.DataFrame:
    """RF uses 1 seed and 100 trees: in Step 2 the seed-to-seed AUC spread was about 0.002,
    and the semantic feature sets make RF several times slower on Colab's CPU."""
    df = df.merge(index, on="commit_id", how="inner")
    rows = []
    for target in sorted(df.project.unique()):
        source, _, test = split_target(df, target)
        source = source.reset_index(drop=True)
        yt, ys = test["buggy"].values, source["buggy"].values
        loc = test["churn"].values.astype(float)
        if yt.min() == yt.max():
            continue
        Es, Et = emb[source["row"].values], emb[test["row"].values]
        pca = PCA(n_components=n_components, random_state=0).fit(Es)   # fitted on source only
        Ps, Pt = pca.transform(Es), pca.transform(Et)
        mu, sd = Ps.mean(0), Ps.std(0)
        Ps, Pt = (Ps - mu) / sd, (Pt - mu) / sd
        Ls, Lt = _logstd_by_project(source), _logstd(test[FEATURES].astype(float).values)
        sets = {"Expert": (Ls, Lt), "Semantic": (Ps, Pt), "Fused": (np.hstack([Ls, Ps]), np.hstack([Lt, Pt]))}
        base = {"target": target, "n_source": len(source), "n_test": len(test)}
        for kind in learners:
            for seed in (seeds if kind == "RF" else (0,)):
                for name, (A, B) in sets.items():
                    clf = _clf(kind, seed, rf_trees).fit(A, ys)
                    p = clf.predict_proba(B)[:, 1]
                    rows.append({**base, "features": name, "learner": kind, "seed": seed,
                                 **evaluate(yt, p, (p >= 0.5).astype(int), loc)})
        log(f"{target}: done")
    return pd.DataFrame(rows)
