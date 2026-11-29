# Run in Google Colab after: from google.colab import drive; drive.mount("/content/drive")
import glob, os
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef, recall_score, roc_auc_score
D = "/content/drive/MyDrive/dissertation"
F = ["la","ld","nf","nd","ns","ent","ndev","age","nuc","aexp","arexp","asexp","fix"]
cols = ["commit_id","project","buggy","author_date"] + F
df = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(D + "/apachejit_with_code/part-*.parquet"))], ignore_index=True)
df = df.drop_duplicates("commit_id")
df["project"] = df.project.str.replace("apache/", "", regex=False)
df.loc[df.project.str.startswith("hadoop"), "project"] = "hadoop"
df["fix"] = df.fix.astype(int); df["buggy"] = df.buggy.astype(int); df["churn"] = df.la + df.ld
df = df.sort_values("author_date").reset_index(drop=True)
emb = np.load(D + "/codebert_embeddings/codebert_mean.npy").astype(np.float32)
ids = pd.read_csv(D + "/codebert_embeddings/commit_ids.csv").commit_id.values
df = df.merge(pd.DataFrame({"commit_id": ids, "row": np.arange(len(ids))}), on="commit_id")
print(len(df), emb.shape)
def z(X, mu=None, sd=None):
    mu = X.mean(0) if mu is None else mu; sd = X.std(0) if sd is None else sd
    return (X - mu) / np.where(sd == 0, 1, sd)
def logstd(X): return z(np.log1p(np.clip(X, 0, None)))
def lsp(d):
    out = np.empty((len(d), len(F)))
    for _, i in d.groupby("project").indices.items(): out[i] = logstd(d.iloc[i][F].astype(float).values)
    return out
def rec20(y, s, loc):
    o = np.argsort(-s, kind="stable"); c = np.cumsum(loc[o]) / max(loc.sum(), 1)
    return y[o][:np.searchsorted(c, 0.2, side="right")].sum() / max(y.sum(), 1)
def clf(k, seed):
    if k == "LR": return LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
rows = []
for t in sorted(df.project.unique()):
    tt = df[df.project == t].sort_values("author_date"); cut = int(len(tt) * 0.7)
    test = tt.iloc[cut:]; src = df[(df.project != t) & (df.author_date < test.author_date.min())].reset_index(drop=True)
    yt, ys = test.buggy.values, src.buggy.values; loc = test.churn.values.astype(float)
    Es, Et = emb[src.row.values], emb[test.row.values]
    p = PCA(n_components=32, random_state=0).fit(Es); Ps, Pt = p.transform(Es), p.transform(Et)
    mu, sd = Ps.mean(0), Ps.std(0); Ps, Pt = (Ps - mu) / sd, (Pt - mu) / sd
    Ls, Lt = lsp(src), logstd(test[F].astype(float).values)
    sets = {"Expert": (Ls, Lt), "Semantic": (Ps, Pt), "Fused": (np.hstack([Ls, Ps]), np.hstack([Lt, Pt]))}
    for k in ("LR", "RF"):
        print(t, k, flush=True)
        for seed in (0,):
            for name, (A, B) in sets.items():
                pr = clf(k, seed).fit(A, ys).predict_proba(B)[:, 1]; pd_ = (pr >= 0.5).astype(int)
                tn = ((pd_ == 0) & (yt == 0)).sum(); fp = ((pd_ == 1) & (yt == 0)).sum()
                rows.append({"target": t, "n_source": len(src), "n_test": len(test), "features": name, "learner": k, "seed": seed,
                    "AUC": roc_auc_score(yt, pr), "MCC": matthews_corrcoef(yt, pd_), "F1": f1_score(yt, pd_, zero_division=0),
                    "Recall": recall_score(yt, pd_, zero_division=0), "PF": fp / max(fp + tn, 1), "Recall@20%": rec20(yt, pr / (loc + 1), loc)})
    print(t, "done", flush=True)
raw = pd.DataFrame(rows)
os.makedirs(D + "/results_step3", exist_ok=True)
raw.to_csv(D + "/results_step3/raw_results_semantic.csv", index=False)
print("=====CSV-START=====")
print(raw.round(5).to_csv(index=False))
print("=====CSV-END=====")
