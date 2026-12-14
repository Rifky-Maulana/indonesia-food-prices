"""Shared helpers: load the clean panel, Lebaran months, distances."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output"

# Idul Fitri (government date). The monthly prices are monthly averages, so the month is what matters.
LEBARAN = {2020: "2020-05-24", 2021: "2021-05-13", 2022: "2022-05-02", 2023: "2023-04-22",
           2024: "2024-04-10", 2025: "2025-03-31", 2026: "2026-03-21"}

LABEL = {"chili_red": "Red chili", "chili_birdseye": "Bird's eye chili", "shallot": "Shallot", "garlic": "Garlic",
         "rice": "Rice", "eggs": "Eggs", "chicken": "Chicken", "beef": "Beef", "sugar": "Sugar",
         "cooking_oil": "Cooking oil"}


def load():
    p = pd.read_parquet(DATA / "prices.parquet")
    p["ym"] = pd.PeriodIndex(p.ym, freq="M")
    m = pd.read_parquet(DATA / "markets.parquet")
    return p, m


def panel(p, item):
    """Months x markets table of prices for one item, with every month in range present."""
    t = p[p.item == item].pivot(index="ym", columns="market_id", values="price")
    return t.reindex(pd.period_range(t.index.min(), t.index.max(), freq="M"))


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))


def lebaran_months():
    return [pd.Period(d, "M") for d in LEBARAN.values()]
