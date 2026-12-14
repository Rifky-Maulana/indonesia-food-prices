"""Write the numbers and map data used on the case study page.

output/web/food.json      chapter numbers (small; bundled into the page)
output/web/food-map.json  221 markets, the coastline, and per month: price, level vs normal, warning risk
                          (loaded by the interactive map in the browser)

Coastline: Natural Earth 1:50m admin-0 countries (public domain), simplified.
"""
import json

import numpy as np
import pandas as pd

from common import DATA, OUT, LABEL, load, panel

WEB = OUT / "web"
BBOX = (94.5, 141.5, -11.2, 6.6)  # lon min, lon max, lat min, lat max
S = 20                               # svg units per degree
MAP_ITEMS = ["shallot", "chili_red", "chili_birdseye", "garlic", "rice"]


def xy(lon, lat):
    return round((lon - BBOX[0]) * S, 1), round((BBOX[3] - lat) * S, 1)


def dp(pts, tol):
    """Douglas-Peucker simplification of a list of (x, y)."""
    if len(pts) < 3:
        return pts
    a, b = np.array(pts[0]), np.array(pts[-1])
    p = np.array(pts)
    ab = b - a
    n = np.hypot(*ab)
    q = p - a
    d = (np.abs(ab[0] * q[:, 1] - ab[1] * q[:, 0]) / n) if n else np.hypot(q[:, 0], q[:, 1])
    i = int(np.argmax(d))
    if d[i] > tol:
        return dp(pts[: i + 1], tol)[:-1] + dp(pts[i:], tol)
    return [pts[0], pts[-1]]


def outline():
    g = json.loads((DATA / "raw" / "naturalearth" / "ne_50m_admin_0_countries.geojson").read_text(encoding="utf-8"))
    out = {}
    for f in g["features"]:
        code = f["properties"]["ADM0_A3"]
        if code not in ("IDN", "MYS", "TLS", "PNG", "BRN", "PHL", "SGP", "AUS"):
            continue
        polys = f["geometry"]["coordinates"]
        if f["geometry"]["type"] == "Polygon":
            polys = [polys]
        parts = []
        for poly in polys:
            ring = poly[0]
            lons, lats = zip(*ring)
            if max(lons) < BBOX[0] or min(lons) > BBOX[1] or max(lats) < BBOX[2] or min(lats) > BBOX[3]:
                continue
            if (max(lons) - min(lons)) < 0.12 and (max(lats) - min(lats)) < 0.12:
                continue  # tiny islets
            pts = dp([xy(lo, la) for lo, la in ring], 0.6)
            if len(pts) < 4:
                continue
            parts.append("M" + "L".join(f"{x:g},{y:g}" for x, y in pts) + "Z")
        out[code] = "".join(parts)
    return out


def level_table(p, item):
    t = panel(p, item)
    base = t.shift(1).rolling(12, min_periods=9).median()
    return t, (t / base - 1) * 100


def main():
    WEB.mkdir(parents=True, exist_ok=True)
    p, mk = load()
    mk = mk.sort_values("market_id").reset_index(drop=True)
    ids = mk.market_id.tolist()
    J = lambda name: json.loads((OUT / name).read_text())
    waves, leb, remote, why, warn, weval, weather, policy, cycle = (
        J("waves.json"), J("lebaran.json"), J("remote.json"), J("why.json"), J("warning.json"),
        J("warning_eval.json"), J("weather.json"), J("policy.json"), J("chili_cycle.json"))
    clean = J("cleaning.json")

    # ---------- map file ----------
    preds = pd.read_parquet(DATA / "warning_preds.parquet")
    preds["target"] = pd.PeriodIndex(preds.ym, freq="M") + 1
    items = {}
    for item in MAP_ITEMS:
        t, lvl = level_table(p, item)
        t, lvl = t.reindex(columns=ids), lvl.reindex(columns=ids)
        months = [str(m) for m in t.index]
        pr = preds[(preds.item == item) & (preds.now == 0)]
        risk = pr.pivot(index="target", columns="market_id", values="blend").reindex(columns=ids)
        rows_p, rows_l, rows_r = [], [], []
        for m in t.index:
            rows_p.append([None if pd.isna(v) else int(round(v / 100) * 100) for v in t.loc[m]])
            rows_l.append([None if pd.isna(v) else int(round(v)) for v in lvl.loc[m]])
            if m in risk.index:
                rows_r.append([None if pd.isna(v) else int(np.floor(v * 100)) for v in risk.loc[m]])  # floor: >= 25 here means >= 0.25
            else:
                rows_r.append(None)
        items[item] = {"label": LABEL[item], "months": months, "price": rows_p, "level": rows_l, "risk": rows_r}
    mapdata = {
        "viewBox": [0, 0, round((BBOX[1] - BBOX[0]) * S), round((BBOX[3] - BBOX[2]) * S)],
        "land": outline(),
        "markets": [{"id": int(r.market_id), "name": r.market, "province": r.province.title(), "region": r.region,
                     "x": xy(r.lon, r.lat)[0], "y": xy(r.lon, r.lat)[1]} for r in mk.itertuples()],
        "items": items,
        "rule": weval["rule"],
        "source": "WFP food prices for Indonesia (HDX, CC BY-IGO); coastline: Natural Earth (public domain)",
    }
    (WEB / "food-map.json").write_text(json.dumps(mapdata, separators=(",", ":")))

    # ---------- page numbers ----------
    def ll(item, reg):
        return waves[item]["leadlag"][reg]["java_last_month"]

    food = {
        "data": {"markets": clean["markets"], "provinces": clean["provinces"], "rows": clean["rows_kept"],
                 "first": "2020-01", "last": "2026-11", "chiliLast": "2024-01",
                 "regions": clean["markets_by_region"], "typos": clean["typo_rows_dropped"]},
        "waves": {it: {"other": ll(it, "other"), "east": ll(it, "east"),
                       "sameOther": waves[it]["leadlag"]["other"]["same_month"],
                       "sameEast": waves[it]["leadlag"]["east"]["same_month"]}
                  for it in ["shallot", "chili_red", "chili_birdseye", "garlic", "chicken", "eggs", "rice", "sugar", "cooking_oil"]},
        "leaders": {it: waves[it]["leaders_top5"] for it in ["shallot", "chili_red"]},
        "decay": {it: waves[it]["decay"] for it in ["chili_red", "shallot", "chicken", "eggs", "rice"]},
        "warning": {it: {"baseRate": weval["by_item"][it]["base_rate"], "rule": weval["by_item"][it]["rule"],
                         "tradeoff": weval["by_item"][it]["tradeoff"], "replays": weval["by_item"][it]["replays"],
                         "quiet": weval["by_item"][it]["quiet_months"],
                         "lift": warn["by_item"][it]["lift_new_spikes"]["blend"],
                         "liftModels": warn["by_item"][it]["lift_new_spikes"],
                         "testMonths": warn["by_item"][it]["test_months"],
                         "aucSeason": warn["by_item"][it]["new_spikes"]["season"]["roc_auc"]}
                    for it in ["shallot", "chili_red", "chili_birdseye", "garlic"]},
        "rule": weval["rule"],
        "importance": warn["importance"],
        "afterSpike": {k: v["path"] for k, v in cycle.items()},
        "afterSpikeStarts": {k: [v["spike_starts"], v["start_months"]] for k, v in cycle.items()},
        "season": {it: leb[it]["month"] for it in ["chili_birdseye", "chili_red", "shallot", "garlic", "chicken"]},
        "lebaran": {it: leb[it]["lebaran"] for it in leb},
        "rain": {k: weather[k] for k in weather if not k.startswith("oni_latest") and not k.startswith("rain_index")},
        "oniLatest": weather["oni_latest"], "rainLatest": weather["rain_index_latest"],
        "basket": remote["basket"], "premium": remote["premium_by_year"], "spikeGap": remote["premium_vs_km"],
        "oil2022": {m: {"java": v["java"], "east": v["east"], "median": v["median"]}
                    for m, v in policy["cooking_oil_2021_2023"].items()},
        "rice": {m: {"java": v["java"], "east": v["east"], "median": v["median"], "markets": v["markets"]}
                 for m, v in policy["rice_2022_2025"].items()},
        "fuel2022": policy["fuel_sep_2022"],
        "spikeShape": why["spike_shape"],
    }
    # season vs normal rainfall at the growing areas (mm/day by calendar month, 2001-2025)
    rain = pd.read_parquet(DATA / "rain.parquet")
    rain = rain[rain.point.str.startswith("grow:")]
    rain["m"] = pd.PeriodIndex(rain.ym, freq="M").month
    rain["y"] = pd.PeriodIndex(rain.ym, freq="M").year
    clim = rain[rain.y <= 2025].groupby(["kind", "m"]).rain_mm_day.mean().round(1)
    food["rainNormal"] = {k: clim[k].to_dict() for k in ("chili", "shallot")}
    (WEB / "food.json").write_text(json.dumps(food, indent=1, default=str))
    print("food.json", (WEB / "food.json").stat().st_size, "bytes; food-map.json", (WEB / "food-map.json").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
