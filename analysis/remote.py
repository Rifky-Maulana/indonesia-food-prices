"""Chapter D: how much more do people far from Java pay?

1. Price premium vs Java per item and year (median market price / median Java price).
2. A basket: what a fixed weekly shopping list costs in each market (latest 12 months), mapped.
3. Distance: premium vs straight-line distance to Jakarta, and does the premium widen in spikes?
"""
import json

import numpy as np
import pandas as pd

from common import OUT, LABEL, haversine, load, panel

ITEMS = ["rice", "eggs", "chicken", "beef", "shallot", "garlic", "sugar", "cooking_oil"]
# A simple weekly list for a household (kg). Fixed weights so markets can be compared; not a CPI basket.
BASKET = {"rice": 5.0, "eggs": 1.0, "chicken": 1.0, "shallot": 0.25, "garlic": 0.25, "sugar": 0.5, "cooking_oil": 1.0}
JKT = (-6.2, 106.85)


def main():
    p, mk = load()
    mk = mk.set_index("market_id")
    res = {"premium_by_year": {}, "premium_vs_km": {}}
    p = p.merge(mk[["region", "province"]], left_on="market_id", right_index=True)
    p["year"] = p.ym.dt.year
    for item in ITEMS:
        x = p[p.item == item]
        t = x.groupby(["year", "region"]).price.median().unstack()
        res["premium_by_year"][item] = {"east": (t.east / t.java).round(2).to_dict(),
                                        "other": (t.other / t.java).round(2).to_dict()}

    # basket, last 12 months available for all basket items
    last = p[p.item.isin(BASKET)].ym.max()
    win = p[(p.ym > last - 12) & p.item.isin(BASKET)]
    mp = win.groupby(["market_id", "item"]).price.median().unstack()
    mp = mp.dropna()
    cost = sum(mp[i] * w for i, w in BASKET.items())
    mk["basket"] = cost
    mk["km_jakarta"] = haversine(mk.lat, mk.lon, *JKT)
    b = mk.dropna(subset=["basket"])
    java_med = b[b.region == "java"].basket.median()
    b = b.assign(index=(b.basket / java_med * 100).round(1))
    res["basket"] = {"weights_kg": BASKET, "window": f"{last - 11}..{last}", "java_median_idr": round(java_med),
                     "by_region": (b.groupby("region").basket.median() / java_med * 100).round(1).to_dict(),
                     "top10": b.sort_values("index", ascending=False).head(10)[["market", "province", "index"]].to_dict("records"),
                     "bottom5": b.sort_values("index").head(5)[["market", "province", "index"]].to_dict("records"),
                     "corr_km": round(float(np.corrcoef(b.km_jakarta, b["index"])[0, 1]), 2)}
    b["kmbin"] = pd.cut(b.km_jakarta, [0, 300, 800, 1500, 2500, 5000])
    res["basket"]["by_km"] = {str(k): round(v, 1) for k, v in b.groupby("kmbin", observed=True)["index"].median().items()}

    # does the gap widen when prices spike? shallot and chili: east/java ratio vs national level
    for item in ["shallot", "chili_red", "eggs", "chicken"]:
        t = panel(p, item)
        reg = mk.region.reindex(t.columns)
        java = t.loc[:, reg == "java"].median(axis=1)
        east = t.loc[:, reg == "east"].median(axis=1)
        gap = (east - java)  # rupiah gap
        ratio = east / java
        lvl = java / java.rolling(12, min_periods=9).median().shift(1)
        d = pd.DataFrame({"gap": gap, "ratio": ratio, "lvl": lvl}).dropna()
        hi = d.lvl >= 1.3
        res["premium_vs_km"][item] = {"ratio_normal": round(d.ratio[~hi].median(), 2),
                                      "ratio_in_java_spike": round(d.ratio[hi].median(), 2) if hi.any() else None,
                                      "gap_idr_normal": round(d.gap[~hi].median()),
                                      "gap_idr_in_java_spike": round(d.gap[hi].median()) if hi.any() else None,
                                      "spike_months": int(hi.sum())}
    b[["market", "province", "region", "lat", "lon", "km_jakarta", "basket", "index"]].to_csv(OUT / "basket_by_market.csv")
    (OUT / "remote.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
