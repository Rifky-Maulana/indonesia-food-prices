"""Download monthly rainfall from NASA POWER (MERRA-2 corrected precipitation, mm/day), free and open data.

Points: the middle of each province's markets, plus the main chili and shallot growing areas.
Monthly API for 2001-2025, daily API for 2026 (averaged to months). One request per second.
Output: data/raw/weather/power_<name>.json (cached) and data/rain.parquet (point x month, mm/day).
"""
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "weather"
API = "https://power.larc.nasa.gov/api/temporal"

# Main growing areas (approximate centres). Sources: Ministry of Agriculture production statistics and
# news coverage name these districts as the largest chili / shallot producers.
GROWERS = {
    "brebes": (-6.87, 109.04, "shallot"), "nganjuk": (-7.60, 111.90, "shallot"),
    "probolinggo": (-7.75, 113.20, "shallot"), "bima": (-8.45, 118.70, "shallot"),
    "enrekang": (-3.55, 119.85, "shallot"), "solok": (-0.80, 100.65, "shallot"),
    "garut": (-7.20, 107.90, "chili"), "magelang": (-7.45, 110.25, "chili"),
    "kediri": (-7.80, 112.00, "chili"), "karo": (3.10, 98.50, "chili"),
}


def get(url, path):
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = json.loads(r.read())
            path.write_text(json.dumps(data))
            time.sleep(1)
            return data
        except Exception as e:  # network hiccup: wait and retry
            print("  retry", attempt + 1, e)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(url)


def series(name, lat, lon):
    m = get(f"{API}/monthly/point?parameters=PRECTOTCORR&community=AG&longitude={lon}&latitude={lat}"
            f"&start=2001&end=2025&format=JSON", RAW / f"power_{name}_monthly.json")
    v = m["properties"]["parameter"]["PRECTOTCORR"]
    s = {pd.Period(f"{k[:4]}-{k[4:]}", "M"): x for k, x in v.items() if k[4:] != "13" and x != -999}
    d = get(f"{API}/daily/point?parameters=PRECTOTCORR&community=AG&longitude={lon}&latitude={lat}"
            f"&start=20260101&end=20261130&format=JSON", RAW / f"power_{name}_2026.json")
    dv = pd.Series(d["properties"]["parameter"]["PRECTOTCORR"])
    dv = dv[dv != -999]
    dv.index = pd.to_datetime(dv.index, format="%Y%m%d").to_period("M")
    for mth, x in dv.groupby(level=0).mean().items():
        s[mth] = round(float(x), 2)
    return pd.Series(s, name=name).sort_index()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    mk = pd.read_parquet(ROOT / "data" / "markets.parquet")
    points = {f"prov:{p}": (round(g.lat.median(), 2), round(g.lon.median(), 2), "province")
              for p, g in mk.groupby("province")}
    points.update({f"grow:{k}": v for k, v in GROWERS.items()})
    out = []
    for i, (name, (lat, lon, kind)) in enumerate(points.items(), 1):
        safe = name.replace(":", "_").replace(" ", "_").lower()
        s = series(safe, lat, lon)
        out.append(pd.DataFrame({"point": name, "kind": kind, "lat": lat, "lon": lon,
                                 "ym": s.index.astype(str), "rain_mm_day": s.to_numpy()}))
        print(f"{i}/{len(points)} {name}: {len(s)} months, last {s.index.max()}")
    pd.concat(out).to_parquet(ROOT / "data" / "rain.parquet", index=False)


if __name__ == "__main__":
    main()
