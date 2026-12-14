"""Why do prices rise? Testing what people say against the data.

H1 "Farmers all plant chili after a price spike, so a glut follows" (cobweb cycle).
   If true: a price above its seasonal norm now predicts a price BELOW norm some months later
   (chili: first harvest ~3-4 months after planting; shallot ~2 months).
   Test on the national series 2007-2020 (long) and the market panel 2020-2024/26.
H2 "Middlemen hold stock back" (hoarding).
   Retail prices cannot show who holds stock. What they can show: whether spikes are local or nationwide,
   how long they last, and whether the item can be stored at all. A storable item (garlic, shallot for a
   few months) can be held back; fresh chili rots within days to weeks.
H3 "The season is wrong for growing" -> calendar effects (lebaran.py) and rainfall (weather.py).
"""
import json

import numpy as np
import pandas as pd

from common import DATA, OUT, LABEL, load, panel

NAT = {"Chili (red)": "chili_red", "Chili (bird's eye)": "chili_birdseye", "Rice": "rice", "Eggs": "eggs",
       "Meat (chicken, broiler)": "chicken", "Sugar": "sugar", "Oil (vegetable)": "cooking_oil"}


def deseason(s):
    """log series -> deviation from its 13-month centred median, minus the calendar-month average."""
    d = s - s.rolling(13, center=True, min_periods=9).median()
    return d - d.groupby(d.index.month).transform("mean")


def deseason_trailing(s):
    """Same idea but using only the past: deviation from the trailing 12-month median."""
    d = s - s.shift(1).rolling(12, min_periods=9).median()
    return d - d.groupby(d.index.month).transform("mean")


def response(dev, ks=range(1, 13)):
    """Slope of dev[t+k] on dev[t] for each k (pooled over columns if a DataFrame)."""
    out = {}
    for k in ks:
        a = dev.shift(-k)
        if isinstance(dev, pd.DataFrame):
            x, y = dev.to_numpy().ravel(), a.to_numpy().ravel()
        else:
            x, y = dev.to_numpy(), a.to_numpy()
        ok = ~(np.isnan(x) | np.isnan(y))
        x, y = x[ok], y[ok]
        out[k] = round(float(np.dot(x - x.mean(), y - y.mean()) / np.dot(x - x.mean(), x - x.mean())), 2)
    return out


def after_spike(dev, thr=np.log(1.3), ks=range(1, 13)):
    """Average deviation k months after a month that was >= 30% above normal (only first month of each run)."""
    start = (dev >= thr) & ~(dev.shift(1) >= thr)
    out = {}
    for k in ks:
        a = dev.shift(-k)
        v = a.where(start).stack().dropna() if isinstance(dev, pd.DataFrame) else a[start].dropna()
        out[k] = round(float(np.expm1(v.mean()) * 100), 1) if len(v) else None
    n = int(start.to_numpy().sum())
    return out, n


def spike_shape(p, item, thr=0.3):
    t = panel(p, item)
    base = t.shift(1).rolling(12, min_periods=9).median()
    sp = ((t / base - 1) >= thr) & base.notna()
    # run lengths per market
    runs = []
    for c in sp.columns:
        s = sp[c].to_numpy()
        n = 0
        for v in s:
            if v:
                n += 1
            elif n:
                runs.append(n)
                n = 0
        if n:
            runs.append(n)
    share = sp.sum(axis=1) / base.notna().sum(axis=1)
    spiking = sp.to_numpy().sum()
    # of all market-months in a spike, how many happened while >= half of all markets were also spiking
    together = (sp.to_numpy() & (share.to_numpy()[:, None] >= 0.5)).sum()
    return {"runs": len(runs), "median_run_months": float(np.median(runs)) if runs else None,
            "share_runs_1_month": round(float(np.mean(np.array(runs) == 1)), 2) if runs else None,
            "share_of_spike_months_when_half_the_country_spikes": round(float(together / spiking), 2) if spiking else None}


def placebo(s, reps=1000, seed=3):
    """Null band for the slopes: random series with the same length, month-to-month persistence and
    noise as s (an AR(1) on the deseasoned log price, no cycle), pushed through the same filter."""
    rng = np.random.default_rng(seed)
    d = deseason(s).dropna()
    phi = float(np.corrcoef(d[:-1], d[1:])[0, 1])
    sd = float(d.std() * np.sqrt(1 - phi ** 2))
    n = len(s)
    sims = []
    for _ in range(reps):
        e = rng.normal(0, sd, n + 50)
        x = np.zeros(n + 50)
        for i in range(1, n + 50):
            x[i] = phi * x[i - 1] + e[i]
        z = pd.Series(x[50:], index=s.index)
        sims.append(list(response(deseason(z)).values()))
    sims = np.array(sims)
    lo, hi = np.percentile(sims, [2.5, 97.5], axis=0)
    return {k + 1: [round(a, 2), round(b, 2)] for k, (a, b) in enumerate(zip(lo, hi))}, round(phi, 2)


def main():
    p, mk = load()
    res = {"cobweb_national": {}, "cobweb_markets": {}, "after_spike_markets": {}, "spike_shape": {}}

    nat = pd.read_parquet(DATA / "national.parquet")
    nat["ym"] = pd.PeriodIndex(nat.ym, freq="M")
    for name, key in NAT.items():
        s = nat[nat.commodity == name].set_index("ym").price.sort_index()
        if s.empty:
            continue
        s = np.log(s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M")).interpolate(limit=2))
        dev = deseason(s)
        band, phi = placebo(s.dropna())
        res["cobweb_national"][key] = {"months": int(s.notna().sum()), "slope_k": response(dev),
                                       "null_band_95": band, "phi": phi,
                                       "after_spike": after_spike(deseason_trailing(s))}
        print(f"   null band k=3..7:", {k: band[k] for k in range(3, 8)}, "phi", phi)
        print(f"national {LABEL[key]:16s} n={int(s.notna().sum())} slope by k:", res['cobweb_national'][key]['slope_k'])
        print(f"   after a spike (avg % vs normal, k=1..12; n spikes):", res['cobweb_national'][key]['after_spike'])

    for item in ["chili_red", "chili_birdseye", "shallot", "garlic", "chicken", "eggs"]:
        t = np.log(panel(p, item))
        dev = t.apply(deseason)
        res["cobweb_markets"][item] = response(dev)
        res["after_spike_markets"][item] = after_spike(t.apply(deseason_trailing))
        res["spike_shape"][item] = spike_shape(p, item)
        print(f"markets {LABEL[item]:16s} slope by k:", res["cobweb_markets"][item])
        print(f"   after a spike:", res["after_spike_markets"][item])
        print(f"   shape:", res["spike_shape"][item])
    (OUT / "why.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
