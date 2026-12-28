"""ITU AI/ML in 5G Challenge 2023 - BS energy modelling, v2: fair comparison of a PyTorch MLP with
gradient boosting, several seeds, a split by time and a split by unseen base stations.
Usage: python solve_v2.py <data_dir> <out_dir>
<data_dir> must contain the challenge files renamed to bs_config.csv, cell_load.csv and energy.csv.
"""
import sys, json, time, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

D, OUT = sys.argv[1], sys.argv[2]
torch.set_num_threads(2)
cfg = pd.read_csv(f"{D}/bs_config.csv")
cell = pd.read_csv(f"{D}/cell_load.csv")
en = pd.read_csv(f"{D}/energy.csv")
ES = [f"ESMode{i}" for i in range(1, 7)]
for d in (cell, en):
    d["Time"] = pd.to_datetime(d["Time"], format="mixed")

# ---- features per (BS, hour); Energy is never a feature ----
c = cell.merge(cfg, on=["BS", "CellName"], how="left")
c["es_any"] = (c[ES].sum(axis=1) > 0).astype(float)
c["es_sum"] = c[ES].sum(axis=1)
c["ant_load"] = c.load * c.Antennas
c["bw_load"] = c.load * c.Bandwidth
X = c.groupby(["BS", "Time"]).agg(
    n_cells=("CellName", "nunique"), load_sum=("load", "sum"), load_mean=("load", "mean"),
    load_max=("load", "max"), es_any=("es_any", "sum"), es_sum=("es_sum", "sum"),
    ant_sum=("Antennas", "sum"), bw_sum=("Bandwidth", "sum"), bw_max=("Bandwidth", "max"),
    tx_mean=("TXpower", "mean"), tx_max=("TXpower", "max"), freq_mean=("Frequency", "mean"),
    ant_load=("ant_load", "sum"), bw_load=("bw_load", "sum"),
    **{f"{m}_sum": (m, "sum") for m in ES}).reset_index()
st = cfg.sort_values("CellName").groupby("BS").agg(
    ru=("RUType", lambda s: int(s.iloc[0].replace("Type", ""))),
    mode1=("Mode", lambda s: (s == "Mode1").mean())).reset_index()
X = X.merge(st, on="BS", how="left")
X["hour"] = X.Time.dt.hour; X["dow"] = X.Time.dt.dayofweek
X["bs_load_week"] = X.groupby("BS").load_mean.transform("mean")
df = en.merge(X, on=["BS", "Time"], how="inner").dropna(subset=["Energy"]).reset_index(drop=True)
FEATS = [f for f in X.columns if f not in ("BS", "Time")]
RU = sorted(df.ru.unique())
print("rows", len(df), "BS", df.BS.nunique(), df.Time.min(), df.Time.max(), flush=True)

def metrics(y, p):
    p = np.clip(p, 0.1, None)
    return {"WMAPE": float(np.abs(y - p).sum() / y.sum() * 100), "MAPE": float(np.mean(np.abs(y - p) / y) * 100),
            "RMSE": float(np.sqrt(np.mean((y - p) ** 2)))}

def design(d, onehot):
    A = d[FEATS].fillna(0).values.astype(np.float32)
    if onehot:
        A = np.hstack([A, np.stack([(d.ru.values == r) for r in RU], 1).astype(np.float32)])
    return A

class MLP(nn.Module):
    def __init__(s, n):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(s, x): return s.f(x).squeeze(-1)

def fit_mlp(Xtr, ytr, Xva, yva, seed, epochs=40):
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    xt, xv = torch.tensor((Xtr - mu) / sd), torch.tensor((Xva - mu) / sd)
    yt, yv = torch.tensor(np.log(ytr), dtype=torch.float32), np.log(yva)
    m = MLP(xt.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs); lossf = nn.HuberLoss(delta=0.3)
    best, bs = 1e9, None
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 512):
            idx = perm[i:i + 512]; opt.zero_grad(); lossf(m(xt[idx]), yt[idx]).backward(); opt.step()
        sched.step(); m.eval()
        with torch.no_grad(): v = float(np.mean(np.abs(m(xv).numpy() - yv)))
        if v < best: best, bs = v, {k: t.clone() for k, t in m.state_dict().items()}
    m.load_state_dict(bs); m.eval()
    lo, hi = np.log(0.7 * ytr.min()), np.log(1.2 * ytr.max())  # keep predictions near the range of the training targets
    return lambda A: np.exp(np.clip(m(torch.tensor((A - mu) / sd)).detach().numpy(), lo, hi))

def run_models(tr, va, te, seeds):
    """tr: training rows, va: validation rows (for MLP early stopping only), te: evaluation rows."""
    out = {}; yte = te.Energy.values
    Xtr_n, Xva_n, Xte_n = design(tr, False), design(va, False), design(te, False)
    Xtr_o, Xva_o, Xte_o = design(tr, True), design(va, True), design(te, True)
    trva = tr; Xall_n = Xtr_n; yall = tr.Energy.values  # same training rows for every model; va only used for MLP early stopping
    # per-BS mean baseline (BSs unseen in training fall back to the global mean)
    bm = trva.groupby("BS").Energy.mean(); out["BS mean"] = [metrics(yte, te.BS.map(bm).fillna(yall.mean()).values)]
    mu, sd = Xall_n.mean(0), Xall_n.std(0) + 1e-9
    out["Ridge"] = [metrics(yte, Ridge(alpha=1.0).fit((Xall_n - mu) / sd, yall).predict((Xte_n - mu) / sd))]
    out["Gradient boosting"], out["Random forest"], out["PyTorch MLP"] = [], [], []
    for s in seeds:
        g = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.08, max_leaf_nodes=63, max_features=0.8, random_state=s)
        out["Gradient boosting"].append(metrics(yte, g.fit(Xall_n, yall).predict(Xte_n)))
        f = RandomForestRegressor(n_estimators=100, min_samples_leaf=3, max_features=0.6, n_jobs=-1, random_state=s)
        out["Random forest"].append(metrics(yte, f.fit(Xall_n, yall).predict(Xte_n)))
        pr = fit_mlp(Xtr_o, tr.Energy.values, Xva_o, va.Energy.values, s)
        out["PyTorch MLP"].append(metrics(yte, pr(Xte_o)))
        print("  seed", s, {k: round(v[-1]["WMAPE"], 2) for k, v in out.items() if len(v) > s}, flush=True)
    return out

def summarise(out):
    return {k: {m: [float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v]))] for m in ("WMAPE", "MAPE", "RMSE")} | {"n_runs": len(v)} for k, v in out.items()}

SEEDS = [0, 1, 2, 3, 4]
res = {}
# ---- Split A: by time. Train = first 4 days, validation = day 5 (MLP early stopping only), test = remaining days ----
days = (df.Time - df.Time.min()).dt.total_seconds() // 86400
tr, va, te = df[days < 4], df[(days >= 4) & (days < 5)], df[days >= 5]
print("A time split", len(tr), len(va), len(te), flush=True)
t0 = time.time(); a = run_models(tr, va, te, SEEDS); print("A done", round(time.time() - t0), "s", flush=True)
res["A_time_split_last_2_days"] = summarise(a)
# ---- Split B: unseen base stations, 5-fold by BS, repeated 2 times with different BS shuffles ----
bsl = np.array(sorted(df.BS.unique())); B = {}
for rep in range(2):
    rng = np.random.RandomState(100 + rep); perm = rng.permutation(bsl); folds = np.array_split(perm, 5)
    for k, fb in enumerate(folds):
        te_b = df[df.BS.isin(fb)]; rest = df[~df.BS.isin(fb)]
        vb = rng.choice(rest.BS.unique(), size=int(0.1 * rest.BS.nunique()), replace=False)
        o = run_models(rest[~rest.BS.isin(vb)], rest[rest.BS.isin(vb)], te_b, [rep * 5 + k])
        for name, v in o.items(): B.setdefault(name, []).extend(v)
        print("B rep", rep, "fold", k, {n: round(v[-1]["WMAPE"], 2) for n, v in B.items()}, flush=True)
res["B_unseen_BS_5fold_x2"] = summarise(B)
res["_meta"] = {"rows": len(df), "seeds": SEEDS, "train_days": "first 4 days (day 5 validation for MLP early stopping)", "test": "remaining days"}
json.dump(res, open(f"{OUT}/results_v2.json", "w"), indent=1)
print(json.dumps(res, indent=1))
