"""Chapter C: Lebaran vs season.

Lebaran moves about 11 days earlier each year (May 2020 -> March 2026), so the calendar month and the
Lebaran month can be told apart. Model, per item, at market level:

    log price deviation from the market's centred 13-month median
        = calendar-month effect + effect of months relative to Lebaran (-3 .. +3) + noise

Fitted by least squares with both sets of dummies; 90% interval from a block bootstrap over years.
"""
import json

import numpy as np
import pandas as pd

from common import OUT, LABEL, lebaran_months, load, panel

RNG = np.random.default_rng(11)
ITEMS = ["shallot", "chili_red", "chili_birdseye", "garlic", "chicken", "eggs", "beef", "sugar", "rice", "cooking_oil"]
K = range(-1, 2)


def design(index):
    leb = lebaran_months()
    rel = pd.Series(np.nan, index=index)
    for m in index:
        d = [(m - l).n for l in leb if abs((m - l).n) <= max(K)]
        if d:
            rel[m] = d[0]
    X = pd.DataFrame(index=index)
    for mo in range(2, 13):
        X[f"m{mo}"] = (index.month == mo).astype(float)
    for k in K:
        X[f"l{k}"] = (rel == k).astype(float)
    return X


def fit(dev):
    """dev: months x markets deviations. Returns lebaran effects and month effects (in %)."""
    X = design(dev.index)
    long = dev.stack().dropna().rename("y").reset_index()
    long.columns = ["ym", "market_id", "y"]
    A = np.c_[np.ones(len(long)), X.loc[long.ym].to_numpy()]
    y = long.y.to_numpy()
    years = long.ym.dt.year.to_numpy()

    def solve(rows):
        return np.linalg.lstsq(A[rows], y[rows], rcond=None)[0]

    b = solve(np.arange(len(y)))
    uy = np.unique(years)
    idx = {u: np.flatnonzero(years == u) for u in uy}
    boots = np.array([solve(np.concatenate([idx[u] for u in RNG.choice(uy, len(uy))])) for _ in range(300)])
    names = ["c"] + list(X.columns)
    lo, hi = np.percentile(boots, [5, 95], axis=0)
    pct = lambda v: round(float(np.expm1(v) * 100), 1)
    leb = {k: [pct(b[names.index(f"l{k}")]), pct(lo[names.index(f"l{k}")]), pct(hi[names.index(f"l{k}")])] for k in K}
    # month effects relative to the average month
    me = np.r_[0, b[1:12]]
    me = me - me.mean()
    month = {m + 1: pct(v) for m, v in enumerate(me)}
    return leb, month


def main():
    p, _ = load()
    res = {}
    for item in ITEMS:
        t = np.log(panel(p, item))
        dev = t - t.rolling(13, center=True, min_periods=9).median()
        leb, month = fit(dev)
        res[item] = {"lebaran": leb, "month": month}
        print(f"\n{LABEL[item]}")
        print("  Lebaran (month rel., % [90% CI]):", {k: v for k, v in leb.items()})
        print("  calendar month (%):", month)
    (OUT / "lebaran.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
