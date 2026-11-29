# Run in Google Colab after: from google.colab import drive; drive.mount("/content/drive")
import glob, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, matthews_corrcoef, recall_score, roc_auc_score
D = "/content/drive/MyDrive/dissertation"
TARGETS, EPOCHS, SEEDS = None, 8, (0, 1, 2)   # settings used for the reported run (Colab CPU)
dev = "cuda" if torch.cuda.is_available() else "cpu"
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
print(len(df), emb.shape, dev, flush=True)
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
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l): ctx.l = l; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.l * g, None
class Net(nn.Module):
    def __init__(self, d_in, n_dom):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU())
        self.y = nn.Linear(32, 1)
        self.d = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, n_dom))
    def forward(self, x, l=0.0):
        h = self.f(x); return self.y(h).squeeze(1), self.d(GRL.apply(h, l))
def train_predict(Xs, ys, ds, Xt, n_dom, adversarial, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(Xs.shape[1], n_dom).to(dev); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    Xs_t = torch.tensor(Xs, dtype=torch.float32, device=dev); ys_t = torch.tensor(ys, dtype=torch.float32, device=dev)
    ds_t = torch.tensor(ds, dtype=torch.long, device=dev); Xt_t = torch.tensor(Xt, dtype=torch.float32, device=dev)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - ys.mean()) / ys.mean(), device=dev)); ce = nn.CrossEntropyLoss()
    bs = 512; steps = int(np.ceil(len(Xs) / bs)); total = EPOCHS * steps; k = 0
    for ep in range(EPOCHS):
        perm = torch.randperm(len(Xs), device=dev)
        for b in range(steps):
            idx = perm[b * bs:(b + 1) * bs]
            lam = (2 / (1 + np.exp(-10 * k / total)) - 1) if adversarial else 0.0; k += 1
            ly, ld_s = net(Xs_t[idx], lam)
            loss = bce(ly, ys_t[idx])
            if adversarial:
                ti = torch.randint(0, len(Xt_t), (len(idx),), device=dev)
                _, ld_t = net(Xt_t[ti], lam)
                loss = loss + ce(ld_s, ds_t[idx]) + ce(ld_t, torch.full((len(idx),), n_dom - 1, device=dev))
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): return torch.sigmoid(net(Xt_t)[0]).cpu().numpy()
rows = []; t0 = time.time()
for t in (TARGETS or sorted(df.project.unique())):
    tt = df[df.project == t].sort_values("author_date"); cut = int(len(tt) * 0.7)
    test = tt.iloc[cut:]; src = df[(df.project != t) & (df.author_date < test.author_date.min())].reset_index(drop=True)
    yt, ys = test.buggy.values, src.buggy.values; loc = test.churn.values.astype(float)
    projs = sorted(src.project.unique()); ds = src.project.map({p: i for i, p in enumerate(projs)}).values; n_dom = len(projs) + 1
    Es, Et = emb[src.row.values], emb[test.row.values]
    p = PCA(n_components=32, random_state=0).fit(Es); Ps, Pt = p.transform(Es), p.transform(Et)
    mu, sd = Ps.mean(0), Ps.std(0); Ps, Pt = (Ps - mu) / sd, (Pt - mu) / sd
    Ls, Lt = lsp(src), logstd(test[F].astype(float).values)
    sets = {"Expert": (Ls, Lt), "Semantic": (Ps, Pt), "Fused": (np.hstack([Ls, Ps]), np.hstack([Lt, Pt]))}
    for name, (A, B) in sets.items():
        for model, adv in (("MLP", False), ("DANN", True)):
            for seed in SEEDS:
                pr = train_predict(A, ys, ds, B, n_dom, adv, seed); pd_ = (pr >= 0.5).astype(int)
                tn = ((pd_ == 0) & (yt == 0)).sum(); fp = ((pd_ == 1) & (yt == 0)).sum()
                rows.append({"target": t, "n_source": len(src), "n_test": len(test), "features": name, "model": model, "seed": seed,
                    "AUC": roc_auc_score(yt, pr), "MCC": matthews_corrcoef(yt, pd_), "F1": f1_score(yt, pd_, zero_division=0),
                    "Recall": recall_score(yt, pd_, zero_division=0), "PF": fp / max(fp + tn, 1), "Recall@20%": rec20(yt, pr / (loc + 1), loc)})
    print(t, "done", round(time.time() - t0), "s", flush=True)
raw = pd.DataFrame(rows)
os.makedirs(D + "/results_step4", exist_ok=True)
raw.to_csv(D + "/results_step4/raw_results_dann.csv", index=False)
print("=====CSV-START=====")
print(raw.round(5).to_csv(index=False))
print("=====CSV-END=====")
