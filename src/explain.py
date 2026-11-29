"""Step 4a (RQ4): do the risk factors a cross-project model relies on stay the same
when it is applied to a new project?

For every target project (same time-aware split as Steps 2-3):
  * CP model  = Random Forest on LogStd expert metrics of the other projects
  * WP model  = Random Forest on the target's own older 70% (reference)
SHAP (TreeExplainer) gives each feature's contribution to each prediction.
Importance = mean |SHAP| per feature. Consistency is measured with Spearman's rho between
importance vectors:
  * source vs target : CP model explained on source commits vs on target test commits
  * CP vs WP         : CP and WP models explained on the same target test commits
Direction = Spearman correlation between a feature's value and its SHAP value
(positive = higher value means higher predicted risk).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from cpdp import _logstd, make_clf
from jit_cpdp import FEATURES, _logstd_by_project, split_target


def _rf(seed=0, trees=100):
    # Depth-limited RF: as accurate as the Step 2 RF on the expert metrics (checked on Kafka:
    # AUC 0.836 vs 0.833) and about 40x faster to explain with SHAP.
    return make_clf("RF", seed).set_params(n_estimators=trees, max_depth=10, min_samples_leaf=20)


def _shap(model, X):
    sv = shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    if isinstance(sv, list):
        sv = sv[1]
    elif sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv


def _sample(n, k, rng):
    return np.arange(n) if n <= k else rng.choice(n, k, replace=False)


def run(df: pd.DataFrame, n_explain=1000, seed=0, log=print):
    rng = np.random.default_rng(seed)
    imp_rows, dir_rows, cons_rows = [], [], []
    for target in sorted(df.project.unique()):
        source, history, test = split_target(df, target)
        source = source.reset_index(drop=True)
        Ls, ys = _logstd_by_project(source), source.buggy.values
        Lt = _logstd(test[FEATURES].astype(float).values)
        cp = _rf(seed).fit(Ls, ys)

        Xh = np.log1p(np.clip(history[FEATURES].astype(float).values, 0, None))
        mu, sd = Xh.mean(0), Xh.std(0)
        sd = np.where(sd == 0, 1, sd)
        wp = _rf(seed).fit((Xh - mu) / sd, history.buggy.values)
        Lt_wp = (np.log1p(np.clip(test[FEATURES].astype(float).values, 0, None)) - mu) / sd

        si = _sample(len(Ls), n_explain, rng)
        ti = _sample(len(Lt), n_explain, rng)
        sv_src = _shap(cp, Ls[si])
        sv_tgt = _shap(cp, Lt[ti])
        sv_wp = _shap(wp, Lt_wp[ti])

        imp = {"CP on source": np.abs(sv_src).mean(0), "CP on target": np.abs(sv_tgt).mean(0),
               "WP on target": np.abs(sv_wp).mean(0)}
        for view, v in imp.items():
            for f, val in zip(FEATURES, v):
                imp_rows.append({"target": target, "view": view, "feature": f, "importance": val})
        for j, f in enumerate(FEATURES):
            x = Lt[ti, j]
            r = spearmanr(x, sv_tgt[:, j]).correlation if np.std(x) > 0 else np.nan
            dir_rows.append({"target": target, "feature": f, "direction_rho": r})
        cons_rows.append({
            "target": target,
            "rho_source_vs_target": spearmanr(imp["CP on source"], imp["CP on target"]).correlation,
            "rho_CP_vs_WP": spearmanr(imp["CP on target"], imp["WP on target"]).correlation,
            "top3_CP_target": ", ".join(np.array(FEATURES)[np.argsort(-imp["CP on target"])[:3]]),
            "top3_WP_target": ", ".join(np.array(FEATURES)[np.argsort(-imp["WP on target"])[:3]]),
        })
        log(f"{target}: done")
    return pd.DataFrame(imp_rows), pd.DataFrame(dir_rows), pd.DataFrame(cons_rows)
