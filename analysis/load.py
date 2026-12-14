"""Read the WFP / HDX CSV and write a clean monthly panel.

Input : data/raw/wfp_food_prices_idn.csv  (HDX "WFP food prices for Indonesia", CC BY-IGO)
Output: data/prices.parquet   one row per market x item x month (2020-01 onwards)
        data/national.parquet the national averages 2007-2020
        data/markets.parquet  market, province, district, latitude, longitude, region
        output/cleaning.json  what was kept and dropped
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "wfp_food_prices_idn.csv"
START = "2020-01-01"  # market-level data is dense from here on

# WFP commodity name -> our item key. The "medium" shallot/garlic/rice series run 2016-2026 without a break;
# the plain names stop in 2024. Chili stops in Jan 2024 (dense part).
ITEMS = {
    "Chili (red)": "chili_red",
    "Chili (bird's eye)": "chili_birdseye",
    "Onions (shallot, medium)": "shallot",
    "Garlic (medium)": "garlic",
    "Rice (medium quality)": "rice",
    "Eggs": "eggs",
    "Meat (chicken)": "chicken",
    "Meat (beef, first quality)": "beef",
    "Sugar (local)": "sugar",
    "Oil (vegetable)": "cooking_oil",
}

JAVA = {"DKI JAKARTA", "JAWA BARAT", "JAWA TENGAH", "JAWA TIMUR", "BANTEN", "DAERAH ISTIMEWA YOGYAKARTA"}
EAST = {"PAPUA", "PAPUA BARAT", "MALUKU", "MALUKU UTARA", "NUSA TENGGARA TIMUR"}


def region(p):
    return "java" if p in JAVA else "east" if p in EAST else "other"


def main():
    log = {}
    df = pd.read_csv(RAW, dtype={"market_id": "Int64", "commodity_id": "Int64"})
    log["raw_rows"] = len(df)
    df["date"] = pd.to_datetime(df["date"])
    df["ym"] = df["date"].dt.to_period("M")

    nat = df[df.market == "National Average"]
    nat = nat[nat.unit == "KG"][["ym", "commodity", "price", "priceflag"]]
    df = df[df.market != "National Average"]

    log["dropped_not_retail_kg"] = int(((df.pricetype != "Retail") | (df.unit != "KG")).sum())
    df = df[(df.pricetype == "Retail") & (df.unit == "KG") & (df.currency == "IDR")]
    df = df[df.commodity.isin(ITEMS) & (df.date >= START)].copy()
    df["item"] = df.commodity.map(ITEMS)

    dup = df.duplicated(["market_id", "item", "ym"], keep=False)
    log["duplicate_rows"] = int(dup.sum())
    df = (df.groupby(["market_id", "item", "ym"], as_index=False)
            .agg(price=("price", "median"), priceflag=("priceflag", "first"),
                 market=("market", "first"), province=("admin1", "first"), district=("admin2", "first"),
                 lat=("latitude", "first"), lon=("longitude", "first")))

    # Price typos: a single month more than 3x or under 1/3 of the market's own neighbours
    # (median of the 2 months before and after) is treated as a recording error.
    df = df.sort_values(["market_id", "item", "ym"])
    g = df.groupby(["market_id", "item"]).price
    nb = pd.concat([g.shift(k) for k in (-2, -1, 1, 2)], axis=1).median(axis=1)
    ratio = df.price / nb
    bad = (ratio > 3) | (ratio < 1 / 3)
    log["typo_rows_dropped"] = int(bad.sum())
    log["typo_examples"] = df[bad].assign(neighbours=nb[bad].round(0)).head(8)[
        ["market", "item", "ym", "price", "neighbours"]].astype(str).to_dict("records")
    df = df[~bad]

    # Chili: only the dense part (Jan 2020 - Jan 2024); after that only ~50 markets report.
    chili = df.item.str.startswith("chili")
    df = df[~chili | (df.ym <= pd.Period("2024-01", "M"))]

    df["region"] = df.province.map(region)
    markets = (df.groupby("market_id")
                 .agg(market=("market", "first"), province=("province", "first"), district=("district", "first"),
                      lat=("lat", "first"), lon=("lon", "first"), region=("region", "first"),
                      months=("ym", "nunique"))
                 .reset_index())

    cov = df.groupby("item").agg(markets=("market_id", "nunique"), months=("ym", "nunique"),
                                 first=("ym", "min"), last=("ym", "max"), rows=("price", "size"))
    log["items"] = {k: {c: str(v) for c, v in r.items()} for k, r in cov.iterrows()}
    log["rows_kept"] = len(df)
    log["markets"] = len(markets)
    log["provinces"] = int(markets.province.nunique())
    log["markets_by_region"] = markets.region.value_counts().to_dict()

    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "output").mkdir(exist_ok=True)
    out = df.drop(columns=["market", "province", "district", "lat", "lon", "region"])
    out["ym"] = out.ym.astype(str)
    out.to_parquet(ROOT / "data" / "prices.parquet", index=False)
    nat.assign(ym=nat.ym.astype(str)).to_parquet(ROOT / "data" / "national.parquet", index=False)
    markets.to_parquet(ROOT / "data" / "markets.parquet", index=False)
    (ROOT / "output" / "cleaning.json").write_text(json.dumps(log, indent=2, default=str))
    print(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()
