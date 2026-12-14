"""Chapter A: do price moves travel from Java to the rest of Indonesia?

1. Lead-lag: a market outside Java, this month's price change vs Java's change this month and last month
   (Java average excludes nothing: the market is not in Java). Calendar-month effects removed. Block bootstrap
   over months for a 90% interval.
2. Which provinces lead: does a province's change last month predict the rest of the country this month?
3. Distance decay of co-movement, same island vs across the sea.
4. Spike onset: in each nationwide spike, which regions cross the spike line first?
"""
import json

import numpy as np
import pandas as pd

from common import OUT, LABEL, haversine, load, panel

RNG = np.random.default_rng(7)
ITEMS = ["chili_red", "chili_birdseye", "shallot", "garlic", "chicken", "eggs", "rice", "cooking_oil", "sugar", "beef"]
ISLAND = {
    "ACEH": "Sumatra", "SUMATERA UTARA": "Sumatra", "SUMATERA BARAT": "Sumatra", "RIAU": "Sumatra", "JAMBI": "Sumatra",
    "SUMATERA SELATAN": "Sumatra", "BENGKULU": "Sumatra", "LAMPUNG": "Sumatra", "KEPULAUAN BANGKA BELITUNG": "Sumatra",
    "KEPULAUAN RIAU": "Sumatra", "DKI JAKARTA": "Java", "JAWA BARAT": "Java", "JAWA TENGAH": "Java",
    "DAERAH ISTIMEWA YOGYAKARTA": "Java", "JAWA TIMUR": "Java", "BANTEN": "Java", "BALI": "Bali-Nusa Tenggara",
    "NUSA TENGGARA BARAT": "Bali-Nusa Tenggara", "NUSA TENGGARA TIMUR": "Bali-Nusa Tenggara",
    "KALIMANTAN BARAT": "Kalimantan", "KALIMANTAN TENGAH": "Kalimantan", "KALIMANTAN SELATAN": "Kalimantan",
    "KALIMANTAN TIMUR": "Kalimantan", "KALIMANTAN UTARA": "Kalimantan", "SULAWESI UTARA": "Sulawesi",
    "SULAWESI TENGAH": "Sulawesi", "SULAWESI SELATAN": "Sulawesi", "SULAWESI TENGGARA": "Sulawesi",
    "GORONTALO": "Sulawesi", "SULAWESI BARAT": "Sulawesi", "MALUKU": "Maluku", "MALUKU UTARA": "Maluku",
    "PAPUA": "Papua", "PAPUA BARAT": "Papua",
}


def demonth(s):
    """Remove the calendar-month average from a series (seasonality)."""
    return s - s.groupby(s.index.month).transform("mean")


def ols(y, X):
    return np.linalg.lstsq(np.c_[np.ones(len(y)), X], y, rcond=None)[0][1:]


def leadlag(ch, mk):
    """Panel: outer market change on Java change (t, t-1) and own change (t-1). Returns coefs and 90% CI."""
    java_cols = mk.index[mk.region == "java"].intersection(ch.columns)
    java = demonth(ch[java_cols].mean(axis=1))
    res = {}
    for reg in ("other", "east"):
        cols = mk.index[mk.region == reg].intersection(ch.columns)
        y = ch[cols].apply(demonth)
        long = (y.stack().rename("y").reset_index().rename(columns={"level_0": "ym", "level_1": "market_id"}))
        long.columns = ["ym", "market_id", "y"]
        lag = y.shift(1).stack().rename("ylag").reset_index()
        lag.columns = ["ym", "market_id", "ylag"]
        d = long.merge(lag, on=["ym", "market_id"])
        d["j0"] = d.ym.map(java)
        d["j1"] = d.ym.map(java.shift(1))
        d = d.dropna()
        X = d[["j0", "j1", "ylag"]].to_numpy()
        b = ols(d.y.to_numpy(), X)
        months = d.ym.unique()
        idx = {m: np.flatnonzero(d.ym.to_numpy() == m) for m in months}
        boots = []
        for _ in range(400):
            pick = np.concatenate([idx[m] for m in RNG.choice(months, len(months))])
            boots.append(ols(d.y.to_numpy()[pick], X[pick]))
        lo, hi = np.percentile(np.array(boots), [5, 95], axis=0)
        res[reg] = {"same_month": [round(b[0], 2), round(lo[0], 2), round(hi[0], 2)],
                    "java_last_month": [round(b[1], 2), round(lo[1], 2), round(hi[1], 2)],
                    "own_last_month": round(b[2], 2), "n": len(d)}
    # reverse: does the rest of the country lead Java?
    rest = demonth(ch[ch.columns.difference(java_cols)].mean(axis=1))
    d = pd.DataFrame({"j": java, "r1": rest.shift(1), "j1": java.shift(1)}).dropna()
    res["rest_leads_java"] = round(ols(d.j.to_numpy(), d[["r1", "j1"]].to_numpy())[0], 2)
    return res


def leaders(ch, mk):
    """For each province: its change last month -> rest-of-country change this month (controls: rest last month)."""
    out = {}
    for prov, cols in mk.groupby("province").groups.items():
        cols = pd.Index(cols).intersection(ch.columns)
        if len(cols) < 2:
            continue
        own = demonth(ch[cols].mean(axis=1))
        rest = demonth(ch[ch.columns.difference(cols)].mean(axis=1))
        d = pd.DataFrame({"r": rest, "p1": own.shift(1), "r1": rest.shift(1)}).dropna()
        out[prov] = round(ols(d.r.to_numpy(), d[["p1", "r1"]].to_numpy())[0], 3)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def decay(ch, mk):
    ch = ch.loc[:, ch.notna().sum() >= 36]
    cor = ch.corr(min_periods=30).to_numpy()
    ids = ch.columns
    la, lo = mk.loc[ids, "lat"].to_numpy(), mk.loc[ids, "lon"].to_numpy()
    isl = mk.loc[ids, "province"].map(ISLAND).to_numpy()
    i, j = np.triu_indices(len(ids), 1)
    d = pd.DataFrame({"km": haversine(la[i], lo[i], la[j], lo[j]), "r": cor[i, j],
                      "same": isl[i] == isl[j]}).dropna()
    bins = [0, 50, 150, 300, 600, 1000, 2000, 5000]
    d["bin"] = pd.cut(d.km, bins)
    curve = d.groupby("bin", observed=True).r.median().round(2)
    mid = d[(d.km > 300) & (d.km <= 1000)]
    return {"by_km": {f"{int(b.left)}-{int(b.right)}": v for b, v in curve.items()},
            "300_1000km_same_island": round(mid[mid.same].r.median(), 2),
            "300_1000km_across_sea": round(mid[~mid.same].r.median(), 2),
            "pairs_same": int(mid.same.sum()), "pairs_across": int((~mid.same).sum())}


def onsets(p, mk, item, thr=0.3):
    """Spike = price >= 30% above the market's own median of the previous 12 months.
    Episode = months where at least 40% of markets are in a spike; onset = first spike month per market
    within the 4 months up to the episode's peak."""
    t = panel(p, item)
    base = t.shift(1).rolling(12, min_periods=9).median()
    sp = (t / base - 1 >= thr) & base.notna()
    share = sp.sum(axis=1) / base.notna().sum(axis=1)
    hot = share[share >= 0.4]
    if hot.empty:
        return []
    # group consecutive hot months into episodes
    eps, cur = [], [hot.index[0]]
    for m in hot.index[1:]:
        if (m - cur[-1]).n <= 2:
            cur.append(m)
        else:
            eps.append(cur)
            cur = [m]
    eps.append(cur)
    out = []
    for e in eps:
        peak = share.loc[e].idxmax()
        win = pd.period_range(peak - 4, peak, freq="M")
        s = sp.loc[sp.index.intersection(win)]
        first = s.idxmax().where(s.any())  # first spike month per market
        lag = first.dropna().map(lambda m: (m - peak).n)
        reg = mk.loc[lag.index, "region"]
        out.append({"peak": str(peak), "share_at_peak": round(float(share.loc[peak]), 2),
                    "onset_months_before_peak": {r: round(float(-lag[reg == r].mean()), 2) for r in ("java", "other", "east")},
                    "markets": int(len(lag))})
    return out


def main():
    p, mk = load()
    mk = mk.set_index("market_id")
    res = {}
    for item in ITEMS:
        ch = np.log(panel(p, item)).diff()
        r = {"leadlag": leadlag(ch, mk), "decay": decay(ch, mk)}
        if item in ("chili_red", "chili_birdseye", "shallot", "garlic"):
            r["leaders_top5"] = dict(list(leaders(ch, mk).items())[:5])
            r["spike_onsets"] = onsets(p, mk, item)
        res[item] = r
        ll = r["leadlag"]
        print(f"\n{LABEL[item]}: Java last month -> other {ll['other']['java_last_month']}, east {ll['east']['java_last_month']};"
              f" same month other {ll['other']['same_month']}, east {ll['east']['same_month']}; rest->Java {ll['rest_leads_java']}")
        print("   decay", r["decay"])
        if "leaders_top5" in r:
            print("   leaders", r["leaders_top5"])
            for e in r["spike_onsets"]:
                print("   episode", e)
    (OUT / "waves.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
