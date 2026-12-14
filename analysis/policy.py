"""Chapter E: what the price record shows around three policy moments.

1. Cooking oil 2022: retail ceiling (HET) from late January, ceiling on packaged oil lifted mid-March,
   crude palm oil export ban 28 April - 23 May.
2. Fuel price rise, 3 September 2022 (subsidised petrol and diesel).
3. Rice 2023: El Nino dry season, rice ceiling (HET) already in place since March 2023.

Monthly medians across markets with the spread (25th-75th percentile), by region. Descriptive only:
a monthly series cannot separate one policy from everything else happening in the same month.
"""
import json

import numpy as np
import pandas as pd

from common import OUT, LABEL, load, panel


def r0(v):
    return None if pd.isna(v) else round(float(v))


def path(p, mk, item, start, end):
    t = panel(p, item).loc[pd.Period(start, "M"):pd.Period(end, "M")]
    reg = mk.region.reindex(t.columns)
    out = {}
    for m, row in t.iterrows():
        out[str(m)] = {"median": r0(row.median()), "p25": r0(row.quantile(.25)), "p75": r0(row.quantile(.75)),
                       "java": r0(row[reg == "java"].median()), "east": r0(row[reg == "east"].median()),
                       "markets": int(row.notna().sum())}
    return out


def fuel(p, items):
    """Median market change Aug->Oct 2022 vs the same two-month change in other years."""
    out = {}
    for item in items:
        t = np.log(panel(p, item))
        ch2 = (t - t.shift(2)).median(axis=1)
        oct22 = ch2.get(pd.Period("2022-10", "M"))
        others = ch2[(ch2.index.month == 10) & (ch2.index.year != 2022)]
        out[item] = {"aug_oct_2022_pct": round(float(np.expm1(oct22) * 100), 1),
                     "aug_oct_other_years_pct": [round(float(np.expm1(v) * 100), 1) for v in others]}
    return out


def main():
    p, mk = load()
    mk = mk.set_index("market_id")
    res = {"cooking_oil_2021_2023": path(p, mk, "cooking_oil", "2021-07", "2023-06"),
           "rice_2022_2025": path(p, mk, "rice", "2022-07", "2025-06"),
           "fuel_sep_2022": fuel(p, ["rice", "eggs", "chicken", "sugar", "cooking_oil", "shallot", "garlic", "beef"])}
    for k, v in res["cooking_oil_2021_2023"].items():
        print("oil", k, v)
    for k, v in list(res["rice_2022_2025"].items())[::3]:
        print("rice", k, v)
    print(json.dumps(res["fuel_sep_2022"], indent=0))
    (OUT / "policy.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
