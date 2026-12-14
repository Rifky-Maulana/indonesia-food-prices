"""The headline check: after a chili price spike, does a glut follow?

Spike start (market, month s): price >= 30% above the median of that market's previous 12 months, and the
month before was not a spike. Path: price k months after s compared with that same pre-spike normal
(median of s-12..s-1), with the usual calendar-month pattern taken out. k = -3..12.

Comparison: the same path from every other month (no spike start), to show the normal drift (inflation,
trend). Effect = spike path - comparison path. 90% interval: resample the spike START MONTHS (markets that
spike in the same month are one national event, not independent cases).

Run on markets 2020-2024 (red and bird's eye chili) and on the national series 2007-2020.
"""
import json

import numpy as np
import pandas as pd

from common import DATA, OUT, load, panel

RNG = np.random.default_rng(21)
KS = range(-3, 13)
THR = np.log(1.3)


def month_effect(t):
    d = t - t.rolling(13, center=True, min_periods=9).median()
    me = d.stack().groupby(level=0).mean() if isinstance(d, pd.DataFrame) else d
    return me.groupby(me.index.month).mean()


def paths(t):
    """t: months x units log prices. Returns long frame of (start month, unit, k, value, is_spike)."""
    if isinstance(t, pd.Series):
        t = t.to_frame("national")
    me = month_effect(t)
    adj = t - me.reindex(t.index.month).to_numpy()[:, None]
    pre = adj.shift(1).rolling(12, min_periods=9).median()
    lvl = t - t.shift(1).rolling(12, min_periods=9).median()
    spike = (lvl >= THR)
    start = spike & ~spike.shift(1, fill_value=False)
    rows = []
    for k in KS:
        v = adj.shift(-k) - pre
        st = v.stack().rename("v").reset_index()
        st.columns = ["ym", "unit", "v"]
        st["k"] = k
        st["start"] = start.stack().reindex(pd.MultiIndex.from_frame(st[["ym", "unit"]])).to_numpy()
        rows.append(st)
    d = pd.concat(rows).dropna(subset=["v"])
    d["start"] = d.start.astype(bool)
    return d


def summarise(d, reps=1000):
    sp, base = d[d.start], d[~d.start]
    bpath = base.groupby("k").v.mean()
    eff = sp.groupby("k").v.mean() - bpath
    months = sp.ym.unique()
    by = {m: sp[sp.ym == m] for m in months}
    boots = []
    for _ in range(reps):
        pick = pd.concat([by[m] for m in RNG.choice(months, len(months))])
        boots.append(pick.groupby("k").v.mean() - bpath)
    b = pd.concat(boots, axis=1)
    lo, hi = b.quantile(0.05, axis=1), b.quantile(0.95, axis=1)
    pct = lambda x: round(float(np.expm1(x) * 100), 1)
    return {"path": {int(k): [pct(eff[k]), pct(lo[k]), pct(hi[k]), int((sp.k == k).sum())] for k in eff.index},
            "spike_starts": int((sp.k == 0).sum()), "start_months": len(months),
            "start_month_list": sorted(str(m) for m in months)}


def main():
    p, _ = load()
    res = {}
    for item in ("chili_red", "chili_birdseye", "shallot", "garlic"):
        res[f"markets_{item}"] = summarise(paths(np.log(panel(p, item))))
    nat = pd.read_parquet(DATA / "national.parquet")
    nat["ym"] = pd.PeriodIndex(nat.ym, freq="M")
    for name, key in (("Chili (red)", "chili_red"), ("Chili (bird's eye)", "chili_birdseye")):
        s = nat[nat.commodity == name].set_index("ym").price.sort_index()
        s = np.log(s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M")).interpolate(limit=2))
        res[f"national_{key}"] = summarise(paths(s))
    for k, v in res.items():
        print(f"\n{k}: starts {v['spike_starts']} in {v['start_months']} months")
        print("  k: [effect %, lo, hi, n]")
        print("  ", {kk: vv for kk, vv in v["path"].items()})
    (OUT / "chili_cycle.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
