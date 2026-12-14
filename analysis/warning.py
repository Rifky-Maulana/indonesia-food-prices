"""Chapter B: can we warn a market one month before its price spikes?

Spike (market i, item c, month t+1): price >= 30% above the median of that market's previous 12 months
(t-11..t), i.e. a line that is already known when the warning is issued at the end of month t.

The useful case is a NEW spike: the market is not in a spike now but will be next month. Continuing an
existing spike is easy ("still expensive") and is reported separately.

Rolling origin: for each month T from TEST_START, train on every row whose outcome month is <= T,
predict T+1. Retrain every month (data is small). Features use data up to T only.

Models
  persistence : warn if the market is in a spike now
  season      : share of past years with a spike in that calendar month for that market and item (known at T)
  logistic    : a few features (own level, Java level, national share spiking, month)
  lightgbm    : all features below
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from common import OUT, LABEL, haversine, lebaran_months, load, panel

ITEMS = ["shallot", "chili_red", "chili_birdseye", "garlic"]
THR = np.log(1.3)
TEST_START = pd.Period("2022-01", "M")
JKT = (-6.2, 106.85)


def build(p, mk, item):
    t = np.log(panel(p, item))
    base = t.rolling(12, min_periods=9).median()          # median of t-11..t (known at t)
    lvl = t - base                                        # how far above its own normal, now
    tgt_lvl = t.shift(-1) - base                          # next month vs the line known now
    y = (tgt_lvl >= THR).astype(float).where(tgt_lvl.notna())
    now = (lvl >= THR).astype(float).where(lvl.notna())
    ch1 = t.diff()
    reg = mk.region.reindex(t.columns)
    java_lvl = lvl.loc[:, reg == "java"].mean(axis=1)
    java_ch = ch1.loc[:, reg == "java"].mean(axis=1)
    nat_lvl = lvl.mean(axis=1)
    nat_share = now.mean(axis=1)
    java_share = now.loc[:, reg == "java"].mean(axis=1)
    prov = mk.province.reindex(t.columns)
    prov_lvl = lvl.T.groupby(prov).transform("mean").T
    # cobweb: biggest level in the past 3..9 months (a spike then -> more planting -> glut now)
    past_peak = lvl.shift(3).rolling(7, min_periods=3).max()
    vol = ch1.rolling(12, min_periods=6).std()
    leb = lebaran_months()

    def to_next_leb(m):
        d = [(l - m).n for l in leb if (l - m).n >= 0]
        return min(d) if d else np.nan

    rows = []
    for name, f in {"lvl": lvl, "lvl_1": lvl.shift(1), "lvl_2": lvl.shift(2), "ch1": ch1, "ch1_1": ch1.shift(1),
                    "prov_lvl": prov_lvl, "past_peak": past_peak, "vol": vol, "now": now.astype(float),
                    "y": y.astype(float), "tgt_lvl": tgt_lvl}.items():
        s = f.stack()
        s.name = name
        rows.append(s)
    d = pd.concat(rows, axis=1).reset_index()
    d.columns = ["ym", "market_id"] + list(d.columns[2:])
    d["java_lvl"] = d.ym.map(java_lvl)
    d["java_ch"] = d.ym.map(java_ch)
    d["java_lvl_1"] = d.ym.map(java_lvl.shift(1))
    d["nat_lvl"] = d.ym.map(nat_lvl)
    d["nat_share"] = d.ym.map(nat_share)
    d["java_share"] = d.ym.map(java_share)
    d["month_next"] = (d.ym + 1).dt.month
    d["to_lebaran"] = d.ym.map(lambda m: to_next_leb(m + 1))
    d["region"] = d.market_id.map(mk.region).map({"java": 0, "other": 1, "east": 2})
    d["km_jkt"] = d.market_id.map(haversine(mk.lat, mk.lon, *JKT))
    d["item"] = item
    return d.dropna(subset=["lvl", "y"])


FEATS = ["lvl", "lvl_1", "lvl_2", "ch1", "ch1_1", "prov_lvl", "past_peak", "vol", "now", "java_lvl", "java_ch",
         "java_lvl_1", "nat_lvl", "nat_share", "java_share", "month_next", "to_lebaran", "region", "km_jkt"]
LOGIT = ["lvl", "java_lvl", "nat_share", "past_peak"]


def season_rate(train, test):
    """Past share of spikes for market x calendar month (outcome month), shrunk to the item-month rate."""
    g = train.groupby(["market_id", "month_next"]).y.agg(["sum", "count"])
    gm = train.groupby("month_next").y.mean()
    k = test.set_index(["market_id", "month_next"]).index
    s = g.reindex(k)
    prior = test.month_next.map(gm).fillna(train.y.mean()).to_numpy()
    return ((s["sum"].fillna(0).to_numpy() + 2 * prior) / (s["count"].fillna(0).to_numpy() + 2))


SMALL = dict(objective="binary", learning_rate=0.05, num_leaves=7, min_data_in_leaf=200, feature_fraction=0.7,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=7)


def lift_ci(r, mname, reps=500, seed=5):
    """New spikes: average precision / base rate, with a 90% interval from resampling test months."""
    rng = np.random.default_rng(seed)
    sub = r[r.now == 0]
    months = sub.ym.unique()
    idx = {m: np.flatnonzero(sub.ym.to_numpy() == m) for m in months}
    y, s = sub.y.to_numpy(), sub[mname].to_numpy()
    vals = []
    for _ in range(reps):
        pick = np.concatenate([idx[m] for m in rng.choice(months, len(months))])
        if y[pick].sum() == 0:
            continue
        vals.append(average_precision_score(y[pick], s[pick]) / y[pick].mean())
    point = average_precision_score(y, s) / y.mean()
    lo, hi = np.percentile(vals, [5, 95])
    return [round(float(point), 2), round(float(lo), 2), round(float(hi), 2)]


def run(d):
    months = sorted(m for m in d.ym.unique() if m >= TEST_START - 1)
    out = []
    params = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
    for T in months:
        train = d[d.ym + 1 <= T]           # outcome known by end of T
        test = d[d.ym == T]                # predict T+1
        if test.empty or train.y.nunique() < 2:
            continue
        r = test[["ym", "market_id", "item", "y", "now", "tgt_lvl"]].copy()
        r["persistence"] = test.now.to_numpy()
        r["season"] = season_rate(train, test)
        Xl = train[LOGIT].fillna(0)
        lr = LogisticRegression(max_iter=1000).fit(Xl, train.y)
        r["logistic"] = lr.predict_proba(test[LOGIT].fillna(0))[:, 1]
        # pooled across items, item as a category
        Xtr = train[FEATS].assign(item=train.item.astype("category"))
        Xte = test[FEATS].assign(item=pd.Categorical(test.item, categories=Xtr.item.cat.categories))
        m = lgb.train(params, lgb.Dataset(Xtr, train.y), num_boost_round=300)
        r["lightgbm"] = m.predict(Xte)
        # a smaller, more regularised tree model: few national spike episodes, so less room to memorise
        ms = lgb.train(SMALL, lgb.Dataset(Xtr, train.y), num_boost_round=150)
        r["lightgbm_small"] = ms.predict(Xte)
        r["blend"] = (r.logistic + r.lightgbm_small) / 2
        out.append(r)
    return pd.concat(out)


def scores(r, models):
    res = {}
    for case, sub in {"new_spikes": r[r.now == 0], "all": r}.items():
        res[case] = {"rows": len(sub), "spikes": int(sub.y.sum()), "base_rate": round(float(sub.y.mean()), 3)}
        for mname in models:
            if case == "new_spikes" and mname == "persistence":
                continue
            s = sub[mname]
            res[case][mname] = {"avg_precision": round(float(average_precision_score(sub.y, s)), 3),
                                "roc_auc": round(float(roc_auc_score(sub.y, s)), 3)}
    return res


def operating(r, mname, recall_targets=(0.3, 0.5)):
    """New spikes: at a threshold that catches X% of them, how many warnings are right?"""
    sub = r[r.now == 0].sort_values(mname, ascending=False)
    tp = sub.y.cumsum().to_numpy()
    n = np.arange(1, len(sub) + 1)
    rec = tp / sub.y.sum()
    out = {}
    for t in recall_targets:
        i = int(np.argmax(rec >= t))
        out[f"catch_{int(t*100)}pct"] = {"precision": round(float(tp[i] / n[i]), 3),
                                          "warnings_per_100_market_months": round(float(n[i] / len(sub) * 100), 1)}
    return out


def main():
    p, mk = load()
    mk = mk.set_index("market_id")
    d = pd.concat([build(p, mk, it) for it in ITEMS], ignore_index=True)
    r = run(d)
    models = ["persistence", "season", "logistic", "lightgbm", "lightgbm_small", "blend"]
    res = {"by_item": {}, "test_from": str(TEST_START)}
    for it in ITEMS:
        ri = r[r.item == it]
        res["by_item"][it] = scores(ri, models)
        for mname in ("logistic", "lightgbm", "lightgbm_small", "blend"):
            res["by_item"][it][f"operating_{mname}"] = operating(ri, mname)
        res["by_item"][it]["lift_new_spikes"] = {mname: lift_ci(ri, mname) for mname in ("logistic", "lightgbm", "lightgbm_small", "blend")}
        res["by_item"][it]["operating_season"] = operating(ri, "season")
        res["by_item"][it]["test_months"] = f"{ri.ym.min() + 1}..{ri.ym.max() + 1}"
        print(f"\n{LABEL[it]} ({res['by_item'][it]['test_months']})")
        for case in ("new_spikes", "all"):
            print("  ", case, json.dumps(res["by_item"][it][case]))
        print("   lift (AP/base) new spikes [90% CI]:", res["by_item"][it]["lift_new_spikes"])
        print("   operating blend ", res["by_item"][it]["operating_blend"])
        print("   operating season", res["by_item"][it]["operating_season"])
    # feature importance on the full data
    X = d[FEATS].assign(item=d.item.astype("category"))
    m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=40, verbose=-1, seed=7),
                  lgb.Dataset(X, d.y), num_boost_round=300)
    imp = pd.Series(m.feature_importance("gain"), index=X.columns)
    res["importance"] = (imp / imp.sum()).round(3).sort_values(ascending=False).to_dict()
    print("\nimportance", res["importance"])
    r.to_parquet(OUT.parent / "data" / "warning_preds.parquet", index=False)
    (OUT / "warning.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
