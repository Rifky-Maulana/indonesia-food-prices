# A month's warning before food prices spike

Monthly retail prices from 221 markets in 34 Indonesian provinces (2020–2026), used to answer four questions:

1. Do price moves travel from Java to the rest of the country?
2. Can a model warn a market a month before its price spikes, and how often is it right?
3. Why do prices spike? What traders, farmers and the news say, tested against the data.
4. Who pays the most, and which spikes pass while others stay?

Case study: https://rifkymaulana.com/work/food-prices

## Findings

A spike is a month in which a market's price is at least 30% above its own median of the previous 12 months.

**The warning.** The rule is to warn a market when the model gives a 1-in-4 chance or more of a new spike next month. It was tested month by month from 2022, using only data available at the time.

| Item | Test months | New spikes | Warnings that were right | Spikes caught | Better than guessing* |
|---|---|---|---|---|---|
| Shallot | 2022-01 – 2026-11 | 7.9% of market-months | 35% | 22% | 3.0× (2.0–5.3) |
| Red chili | 2022-01 – 2024-01 | 14.2% | 35% | 22% | 2.3× (1.4–4.5) |
| Bird's eye chili | 2022-01 – 2024-01 | 12.8% | 38% | 18% | 2.2× (1.4–3.8) |
| Garlic | 2022-01 – 2026-11 | 2.5% | 31% | 55% | 12.6× (7.0–25.2) |

\* Average precision divided by the base rate. The 90% interval comes from resampling test months.

- The model does not see the first wave of a spike coming. It gave no warning before the first waves of May 2022 and August 2025 (shallot) or March 2022 (red chili).
- Once a spike has started somewhere, the model warns the markets that are next in line. At the end of May 2022, after a first wave had hit 112 markets, it warned 66 more shallot markets, and 61 of them spiked in June (80% of that month's new spikes).
- In quiet months it gave 1–6 warnings per 100 market-months.
- A calendar rule ("spikes happen in the same month every year") did worse than chance for chili.

**Prices travel from Java.**
- About 42% (90% interval 35–49%) of a monthly shallot price move in Java shows up outside Java the next month, and 45% in the east (Papua, Maluku, East Nusa Tenggara). Moves do not travel the other way.
- Red chili moves outside Java in the same month (0.68). Eastern chili barely follows Java at all (0.07).
- Between markets 300–1,000 km apart, chicken prices co-move at 0.69 on the same island but 0.37 across the sea.

**Which spikes pass.**
- A red chili spike was back to its pre-spike normal after about 8 months. In 2020–2024 it then fell about 10% below that normal at 10–12 months (90% interval −16% to −2%). The national series for 2007–2020 shows the return to normal but no clear dip below it.
- A year after a spike, garlic was still 29% above its pre-spike normal and shallot 7%.

**Why prices spike.**

| Claim | Result |
|---|---|
| Farmers all plant chili after high prices, then prices crash | Partly supported: the 10% dip at 10–12 months in 2020–2024 only |
| Middlemen hold stock back | Cannot be tested with retail prices. 83% of chili spike months happen while half the country spikes, which points to supply shocks; fresh chili cannot be held long |
| The season is wrong for growing | Supported. Bird's eye chili's yearly pattern follows normal rainfall (correlation 0.69). A month 1 sd wetter than usual in the chili areas → +12% (5–15%) four months later (2007–2020; not seen in 2020–2024). Shallot: +8% (4.5–12%) the same month |
| Lebaran pushes prices up | Clear only for chicken (+7% in the Lebaran month, +8% the month after) and beef (+0.8%). Not separable from the season for chili and shallot |

**Who pays most.**
- The same weekly shopping list (rice, eggs, chicken, shallot, garlic, sugar, cooking oil) costs 25% more in the east than in Java, and 62–70% more in Wamena.
- In 2022, after the palm oil export ban, cooking oil fell from Rp23,500 to Rp17,650 in Java between April and September. In the east it kept rising, to Rp30,000 in June.

**El Niño.** Rice rose about 2% per point of the Oceanic Niño Index in 2020–2026. The index stood at 2.7 in October 2026.

## Data

- **Prices:** [WFP food prices for Indonesia](https://data.humdata.org/dataset/wfp-food-prices-for-indonesia), HDX, CC BY-IGO. WFP compiled the series from BPS and PIHPS (Bank Indonesia). Retail, IDR per kg, monthly. Download the CSV to `data/raw/wfp_food_prices_idn.csv`.
- **Rainfall:** [NASA POWER](https://power.larc.nasa.gov/) (MERRA-2 corrected precipitation), free and open, fetched by `analysis/weather_fetch.py`.
- **El Niño:** [NOAA CPC Oceanic Niño Index](https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt), public domain.
- **Coastline:** [Natural Earth](https://www.naturalearthdata.com/) 1:50m countries, public domain.

## Method

| Script | What it does |
|---|---|
| `load.py` | Keeps 10 items. Market data runs from 2020 (dense from there); chili stops at Jan 2024, because only ~50 markets report after that. Drops 2 price typos (more than 3× or under ⅓ of the neighbouring months). |
| `waves.py` | Lead-lag panel regressions with calendar-month effects removed and block-bootstrap intervals; province leaders; distance decay; spike onsets. |
| `lebaran.py` | Lebaran month dummies (−1, 0, +1) next to calendar-month dummies. Lebaran moves ~11 days a year, so the two can be told apart. |
| `chili_cycle.py` | Price path after a spike, against a fixed pre-spike normal and a no-spike comparison. Resampled by spike month. |
| `why.py` | Spike shape (length, how many markets spike together) and a cobweb test with a random-series null. |
| `warning.py` | Rolling-origin backtest that retrains every month. Compares persistence, a calendar rate, logistic regression, LightGBM, a small regularised LightGBM, and a blend of logistic + small LightGBM (the model used on the page). |
| `warning_eval.py` | The fixed 25% rule, the trade-off at other thresholds, and replays of the biggest spike months. |
| `weather_fetch.py`, `weather.py` | Rainfall anomalies at 10 chili and shallot growing areas; ONI. |
| `remote.py`, `policy.py` | Shopping list by market, the east/Java premium, cooking oil 2022, rice 2022–2025, and the fuel price rise of September 2022. |
| `export_web.py` | Writes `output/web/food.json` and `output/web/food-map.json` for the case study page. |

## Limits

- Prices are monthly averages, so nothing faster than a month can be seen.
- Prices are retail only. There are no farm-gate prices, so traders' margins cannot be measured.
- Chili has only four years of market-level data (2020 – Jan 2024).
- There are only a handful of nationwide spike episodes, so intervals are wide.
- Most results are associations, not proof of cause.
- The rainfall effect on chili shows up in 2007–2020 but not in 2020–2024.
- Growing-area locations are approximate district centres.

## Run it

```
python -m venv .venv
.venv\Scripts\activate          # Windows; macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# put wfp_food_prices_idn.csv in data/raw/, oni.ascii.txt as data/raw/weather/oni.txt,
# and ne_50m_admin_0_countries.geojson in data/raw/naturalearth/
for s in load weather_fetch waves lebaran remote why chili_cycle warning warning_eval weather policy export_web; do python analysis/$s.py; done
```

Code: MIT licence. Price data: CC BY-IGO, credit to the World Food Programme (sources BPS and Bank Indonesia PIHPS).
