"""ITU AI/ML in 5G Challenge 2023 - base-station energy consumption modelling.
Predicts hourly BS energy from cell configuration, hourly cell load and energy-saving (ES) modes.
Usage: python solve.py <data_dir> <out_dir>
<data_dir> must contain the challenge files renamed to bs_config.csv, cell_load.csv, energy.csv and test_template.csv.
"""
import sys, json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

D, OUT = sys.argv[1], sys.argv[2]
cfg = pd.read_csv(f"{D}/bs_config.csv")
cell = pd.read_csv(f"{D}/cell_load.csv")
en = pd.read_csv(f"{D}/energy.csv")
te = pd.read_csv(f"{D}/test_template.csv")
ES = [f"ESMode{i}" for i in range(1, 7)]
for _d in (cell, en, te):
    _d["Time"] = pd.to_datetime(_d["Time"], format="mixed", dayfirst=False)

# ---- features at (BS, hour) level (no Energy used as a feature) ----
c = cell.merge(cfg, on=["BS", "CellName"], how="left")
c["cell_idx"] = c.CellName.str.extract(r"(\d+)").astype(int)
c["es_any"] = (c[ES].sum(axis=1) > 0).astype(float)
c["es_sum"] = c[ES].sum(axis=1)
c["ant_load"] = c.load * c.Antennas
c["bw_load"] = c.load * c.Bandwidth
g = c.groupby(["BS", "Time"])
X = g.agg(n_cells=("CellName", "nunique"), load_sum=("load", "sum"), load_mean=("load", "mean"),
          load_max=("load", "max"), es_any=("es_any", "sum"), es_sum=("es_sum", "sum"),
          ant_sum=("Antennas", "sum"), bw_sum=("Bandwidth", "sum"), bw_max=("Bandwidth", "max"),
          tx_mean=("TXpower", "mean"), tx_max=("TXpower", "max"), freq_mean=("Frequency", "mean"),
          ant_load=("ant_load", "sum"), bw_load=("bw_load", "sum"),
          **{f"{m}_sum": (m, "sum") for m in ES}).reset_index()
# BS-level RU type and mode (type of the first cell; mode share)
bs_static = cfg.sort_values("CellName").groupby("BS").agg(
    ru=("RUType", lambda s: int(s.iloc[0].replace("Type", ""))),
    mode1=("Mode", lambda s: (s == "Mode1").mean())).reset_index()
X = X.merge(bs_static, on="BS", how="left")
t = pd.to_datetime(X.Time)
X["hour"] = t.dt.hour; X["dow"] = t.dt.dayofweek
# BS temporal context: mean load of same BS over the whole period (known without energy)
X["bs_load_week"] = X.groupby("BS").load_mean.transform("mean")
FEATS = [f for f in X.columns if f not in ("BS", "Time")]

train = en.merge(X, on=["BS", "Time"], how="inner").dropna(subset=["Energy"])
print("train rows", len(train), "BS", train.BS.nunique())

def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"MAPE_%": float(np.mean(np.abs(y - p) / y) * 100),
            "WMAPE_%": float(np.abs(y - p).sum() / y.sum() * 100),
            "RMSE": float(np.sqrt(np.mean((y - p) ** 2))), "MAE": float(np.mean(np.abs(y - p)))}

models = {
  "Ridge (linear)": lambda: Ridge(alpha=1.0),
  "RandomForest": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=0),
  "HistGradientBoosting": lambda: HistGradientBoostingRegressor(max_iter=500, learning_rate=0.08, max_leaf_nodes=63, random_state=0),
}
res = {}
# (a) unseen BSs: 5-fold GroupKFold by BS  (the hardest case; mirrors base stations without energy labels in the training data)
# (b) unseen hours of seen BSs: random 20% of hours held out (mirrors the test template: same period, missing hours)
rng = np.random.RandomState(0)
hours = np.sort(train.Time.unique()); hold = set(rng.choice(hours, size=int(0.2 * len(hours)), replace=False))
is_hold = train.Time.isin(hold)
for name, mk in models.items():
    Xm = train[FEATS].fillna(0).values
    if name.startswith("Ridge"):
        mu, sd = Xm.mean(0), Xm.std(0) + 1e-9; Xm = (Xm - mu) / sd
    y = train.Energy.values
    # (b)
    m = mk().fit(Xm[~is_hold.values], y[~is_hold.values]); pb = m.predict(Xm[is_hold.values])
    rb = metrics(y[is_hold.values], np.clip(pb, 0.1, None))
    # (a)
    pa = np.zeros(len(y))
    for tr, va in GroupKFold(5).split(Xm, y, train.BS.values):
        pa[va] = mk().fit(Xm[tr], y[tr]).predict(Xm[va])
    ra = metrics(y, np.clip(pa, 0.1, None))
    res[name] = {"unseen_hours": rb, "unseen_BS_5fold": ra}
    print(name, "hours", rb, "BS", ra, flush=True)
# baseline: per-BS mean (seen BSs only, unseen hours)
bsmean = train[~is_hold].groupby("BS").Energy.mean()
ph = train[is_hold].BS.map(bsmean).fillna(train.Energy.mean())
res["Baseline: BS mean"] = {"unseen_hours": metrics(train[is_hold].Energy, ph)}
print(res["Baseline: BS mean"])

# ---- final model on all labelled rows, predictions for the test template ----
Xt = te.merge(X, on=["BS", "Time"], how="left")
best = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.08, max_leaf_nodes=63, random_state=0)
best.fit(train[FEATS].fillna(0).values, train.Energy.values)
cover = Xt[FEATS].notna().all(axis=1).mean()
te["Energy_pred"] = np.clip(best.predict(Xt[FEATS].fillna(0).values), 0.1, None)
te[["Time", "BS", "Energy_pred", "w"]].to_csv(f"{OUT}/test_predictions.csv", index=False)
res["_meta"] = {"train_rows": int(len(train)), "test_rows": int(len(te)), "test_feature_coverage": float(cover),
                "unseen_test_BS": int(len(set(te.BS) - set(train.BS)))}
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
