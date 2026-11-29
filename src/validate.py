"""Step 5: validation on JIT-Defects4J (Ni et al., 2022), whose defect-inducing labels were
checked by hand rather than assigned by SZZ alone.

5a  Re-run the Step 2 protocol (time-aware leave-one-project-out) inside JIT-Defects4J.
    Do the Step 2 conclusions hold with cleaner labels?
5b  Cross-dataset: train on ApacheJIT (commits authored before the target's test period),
    test on each JIT-Defects4J project's most recent 30%. The two datasets share no commits.

The 13 expert features are mapped by meaning: entropy->ent, exp->aexp, rexp->arexp, sexp->asexp.
Units differ between the datasets (for example, age), which is one more reason LogStd
standardises each project with its own statistics.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from cpdp import _logstd, evaluate, make_clf
from jit_cpdp import FEATURES, TEST_SHARE, _logstd_by_project

RENAME = {"entropy": "ent", "exp": "aexp", "rexp": "arexp", "sexp": "asexp",
          "commit_hash": "commit_id", "is_buggy_commit": "buggy"}


def load_d4j(folder: str) -> pd.DataFrame:
    d = pd.concat([pd.read_pickle(os.path.join(folder, f"features_{s}.pkl")) for s in ("train", "valid", "test")])
    d = d.rename(columns=RENAME)
    d["author_date"] = pd.to_datetime(d["author_date_unix_timestamp"].astype(int), unit="s", utc=True)
    for c in FEATURES:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0).astype(float)
    d["fix"] = d["fix"].astype(bool).astype(int)
    d["buggy"] = d["buggy"].astype(int)
    d["churn"] = d["la"] + d["ld"]
    d["year"] = d["author_date"].dt.year
    return d.drop_duplicates("commit_id").sort_values("author_date").reset_index(drop=True)


def _test_part(d: pd.DataFrame, target: str) -> pd.DataFrame:
    t = d[d.project == target].sort_values("author_date")
    return t.iloc[int(len(t) * (1 - TEST_SHARE)):]


def cross_dataset(apache: pd.DataFrame, d4j: pd.DataFrame, learners=("LR", "RF"), log=print) -> pd.DataFrame:
    apache = apache.copy()
    apache["author_date"] = pd.to_datetime(apache["author_date"], unit="s", utc=True)  # ApacheJIT stores Unix seconds
    rows = []
    for target in sorted(d4j.project.unique()):
        test = _test_part(d4j, target)
        yt = test.buggy.values
        if yt.min() == yt.max():
            continue
        source = apache[apache.author_date < test.author_date.min()].reset_index(drop=True)
        Ls, ys = _logstd_by_project(source), source.buggy.values
        Lt = _logstd(test[FEATURES].values)
        loc = test.churn.values.astype(float)
        for kind in learners:
            p = make_clf(kind, 0).fit(Ls, ys).predict_proba(Lt)[:, 1]
            rows.append({"target": target, "n_source": len(source), "n_test": len(test),
                         "method": "ApacheJIT -> D4J (LogStd)", "learner": kind, "seed": 0,
                         **evaluate(yt, p, (p >= 0.5).astype(int), loc)})
        log(f"{target}: done (ApacheJIT source {len(source):,})")
    return pd.DataFrame(rows)
