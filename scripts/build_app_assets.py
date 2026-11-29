"""Build the files the demo app needs (run once from the project root):

    python scripts/build_app_assets.py

For each of the 13 ApacheJIT projects it trains the cross-project model exactly as in
Step 4a (depth-limited Random Forest on the LogStd expert metrics of the OTHER projects,
commits before the project's test period) and stores it with:
  * the project's own log-scale statistics (LogStd standardises each project by itself)
  * a sample of the project's test-period commits, with their true labels
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import jit_cpdp as j  # noqa: E402
from explain import _rf  # noqa: E402

OUT = os.path.join(ROOT, "app", "assets")
os.makedirs(OUT, exist_ok=True)
PER_PROJECT = 250

df = j.load_apachejit(os.path.join(ROOT, "data", "processed", "apachejit_with_code"))
msgs = pd.concat(pd.read_parquet(f, columns=["commit_id", "commit_message"])
                 for f in sorted(__import__("glob").glob(os.path.join(ROOT, "data", "processed", "apachejit_with_code", "part-*.parquet"))))
msgs = msgs.drop_duplicates("commit_id").set_index("commit_id").commit_message

models, samples = {}, []
rng = np.random.default_rng(0)
for target in sorted(df.project.unique()):
    source, _, test = j.split_target(df, target)
    source = source.reset_index(drop=True)
    model = _rf(0, trees=60).fit(j._logstd_by_project(source), source.buggy.values)
    logx = np.log1p(np.clip(test[j.FEATURES].astype(float).values, 0, None))
    mu, sd = logx.mean(0), logx.std(0)
    sd = np.where(sd == 0, 1, sd)
    risk = model.predict_proba((logx - mu) / sd)[:, 1]
    models[target] = {"model": model, "mu": mu, "sd": sd, "test_risk": np.sort(risk),
                      "n_source": len(source), "n_test": len(test), "test_buggy_rate": float(test.buggy.mean())}
    # sample: keep all buggy up to half, fill with clean, so both kinds are easy to find
    t = test.assign(risk=risk)
    bug, clean = t[t.buggy == 1], t[t.buggy == 0]
    nb = min(len(bug), PER_PROJECT // 2)
    pick = pd.concat([bug.sample(nb, random_state=0), clean.sample(min(len(clean), PER_PROJECT - nb), random_state=0)])
    pick = pick.assign(project=target, message=pick.commit_id.map(msgs).fillna("").str.split("\n").str[0].str.slice(0, 140),
                       date=pd.to_datetime(pick.author_date, unit="s").dt.date.astype(str))
    samples.append(pick[["project", "commit_id", "date", "message", "buggy", "risk"] + j.FEATURES])
    print(target, "done", flush=True)

joblib.dump({"features": j.FEATURES, "projects": models}, os.path.join(OUT, "models.joblib"), compress=3)
pd.concat(samples).to_csv(os.path.join(OUT, "sample_commits.csv"), index=False)
print("saved to", OUT)
