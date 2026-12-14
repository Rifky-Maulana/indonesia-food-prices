"""Chapter F: rain in the growing areas, El Nino, and prices.

Rain anomaly: for each growing area, (rain this month - its 2001-2025 average for that calendar month)
divided by the spread for that calendar month (a z-score). The chili index averages the chili areas, the
shallot index the shallot areas.

Price: log price minus its centred 13-month median, minus the calendar-month average (so the normal
rainy-season pattern is removed and only unusual rain is tested).

Test: slope of price deviation k months later on the rain anomaly now (k = 0..4), with a 90% interval
from a moving-block bootstrap (blocks of 6 months). Samples: national chili 2007-2020 (long) and
market medians 2020-2024 (chili) / 2020-2026 (shallot). El Nino: ONI vs rice and chili, k = 0..9.
"""
import json

import numpy as np
import pandas as pd

from common import DATA, OUT, load, panel

RNG = np.random.default_rng(13)


def zrain(rain, kind):
    r = rain[rain.point.str.startswith("grow:") & (rain.kind == kind)].copy()
    r["ym"] = pd.PeriodIndex(r.ym, freq="M")
    t = r.pivot(index="ym", columns="point", values="rain_mm_day")
    clim = t[t.index.year <= 2025]
    mu = clim.groupby(clim.index.month).mean()
    sd = clim.groupby(clim.index.month).std()
    z = (t - mu.loc[t.index.month].to_numpy()) / sd.loc[t.index.month].to_numpy()
    return z.mean(axis=1), mu.mean(axis=1)


def deseason(s):
    d = s - s.rolling(13, center=True, min_periods=9).median()
    return d - d.groupby(d.index.month).transform("mean")


def slopes(price_dev, x, ks, block=6, reps=500):
    out = {}
    for k in ks:
        d = pd.DataFrame({"y": price_dev.shift(-k), "x": x}).dropna()
        if len(d) < 24:
            continue
        b = np.polyfit(d.x, d.y, 1)[0]
        n = len(d)
        starts = np.arange(n - block + 1)
        bs = []
        for _ in range(reps):
            idx = np.concatenate([np.arange(s, s + block) for s in RNG.choice(starts, n // block + 1)])[:n]
            bs.append(np.polyfit(d.x.to_numpy()[idx], d.y.to_numpy()[idx], 1)[0])
        lo, hi = np.percentile(bs, [5, 95])
        # % price change per 1 standard deviation of the driver
        out[k] = [round(float(np.expm1(b) * 100), 1), round(float(np.expm1(lo) * 100), 1),
                  round(float(np.expm1(hi) * 100), 1), n]
    return out


def oni():
    rows = []
    seas = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6, "JJA": 7, "JAS": 8, "ASO": 9,
            "SON": 10, "OND": 11, "NDJ": 12}
    for line in (DATA / "raw" / "weather" / "oni.txt").read_text().splitlines()[1:]:
        s, y, _, a = line.split()
        rows.append((pd.Period(f"{y}-{seas[s]:02d}", "M"), float(a)))  # centred season -> middle month
    return pd.Series(dict(rows)).sort_index()


def main():
    p, _ = load()
    rain = pd.read_parquet(DATA / "rain.parquet")
    nat = pd.read_parquet(DATA / "national.parquet")
    nat["ym"] = pd.PeriodIndex(nat.ym, freq="M")
    res = {}

    zc, climc = zrain(rain, "chili")
    zs, clims = zrain(rain, "shallot")
    e = oni()

    def natser(name):
        s = nat[nat.commodity == name].set_index("ym").price.sort_index()
        return np.log(s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M")).interpolate(limit=2))

    def mktser(item):
        return np.log(panel(p, item).median(axis=1))

    tests = {
        "chili_red_national_2007_2020": (natser("Chili (red)"), zc),
        "chili_birdseye_national_2007_2020": (natser("Chili (bird's eye)"), zc),
        "chili_red_markets_2020_2024": (mktser("chili_red"), zc),
        "chili_birdseye_markets_2020_2024": (mktser("chili_birdseye"), zc),
        "shallot_markets_2020_2026": (mktser("shallot"), zs),
    }
    for name, (s, x) in tests.items():
        res[name] = slopes(deseason(s), x, range(0, 5))
        print(f"{name:36s} % per +1 sd wetter than usual, k=0..4 [lo, hi, n]:", res[name])

    for name, s in {"rice_national_2007_2020": natser("Rice"), "rice_markets_2020_2026": mktser("rice"),
                    "chili_red_national_2007_2020": natser("Chili (red)")}.items():
        # El Nino works on rice slowly: use deviation from a trailing 12-month median, not deseasoned
        dev = s - s.shift(1).rolling(12, min_periods=9).median()
        res[f"oni->{name}"] = slopes(dev, e, [0, 3, 6, 9])
        print(f"ONI -> {name:30s} % per +1 ONI, k=0,3,6,9:", res[f"oni->{name}"])

    # how much of the normal seasonal pattern lines up with the rainy season?
    lb = json.loads((OUT / "lebaran.json").read_text())
    for item, clim in (("chili_birdseye", climc), ("chili_red", climc), ("shallot", clims)):
        me = pd.Series({int(k): v for k, v in lb[item]["month"].items()})
        res[f"season_vs_rain_{item}"] = round(float(np.corrcoef(me.sort_index(), clim.sort_index())[0, 1]), 2)
        print(f"corr(month effect {item}, normal rain by month):", res[f"season_vs_rain_{item}"])
    res["oni_latest"] = {str(k): v for k, v in e.tail(6).items()}
    res["rain_index_latest"] = {"chili": {str(k): round(v, 2) for k, v in zc.tail(6).items()},
                                "shallot": {str(k): round(v, 2) for k, v in zs.tail(6).items()}}
    print("latest ONI", res["oni_latest"]); print("latest rain z", res["rain_index_latest"])
    (OUT / "weather.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
