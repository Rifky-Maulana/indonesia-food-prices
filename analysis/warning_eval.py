"""Chapter B, part 2: the warning as a rule someone could use.

Rule fixed in advance (not tuned on the test months): warn a market when the blended model gives a
1-in-4 chance or more (>= 25%) that next month's price will be 30% above its normal, and it is not in
a spike already. Reported per item for 2022-2026, plus the full trade-off at other thresholds.

Replays: the months with the most new spikes in the test period. For each, the share of newly spiking
markets that were warned the month before, and how many warnings were wrong.
"""
import json

import numpy as np
import pandas as pd

from common import DATA, OUT, LABEL

RULE = 0.25
GRID = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]


def rule_stats(sub, thr):
    w = sub.blend >= thr
    tp = int((w & (sub.y == 1)).sum())
    return {"warnings": int(w.sum()), "right": tp, "precision": round(tp / w.sum(), 3) if w.sum() else None,
            "caught": round(tp / sub.y.sum(), 3), "new_spikes": int(sub.y.sum()),
            "warnings_per_100": round(float(w.mean() * 100), 1)}


def main():
    r = pd.read_parquet(DATA / "warning_preds.parquet")
    r["target"] = (pd.PeriodIndex(r.ym, freq="M") + 1).astype(str)
    new = r[r.now == 0]
    res = {"rule": RULE, "by_item": {}}
    for it, sub in new.groupby("item"):
        e = {"rule": rule_stats(sub, RULE), "tradeoff": {str(t): rule_stats(sub, t) for t in GRID},
             "base_rate": round(float(sub.y.mean()), 3)}
        # replays: months with most new spikes
        per = sub.groupby("target").agg(new_spikes=("y", "sum"), markets=("y", "size"))
        top = per.sort_values("new_spikes", ascending=False).head(4).index
        e["replays"] = {m: rule_stats(sub[sub.target == m], RULE) | {"markets": int(per.loc[m, "markets"])}
                        for m in sorted(top)}
        # quiet months: no more than 3% of markets newly spiking
        quiet = per[per.new_spikes / per.markets <= 0.03].index
        q = sub[sub.target.isin(quiet)]
        e["quiet_months"] = {"months": len(quiet), "warnings_per_100": round(float((q.blend >= RULE).mean() * 100), 1)}
        res["by_item"][it] = e
        print(f"\n{LABEL[it]} base rate {e['base_rate']}: rule {e['rule']}")
        print("  tradeoff", {t: (v['precision'], v['caught']) for t, v in e['tradeoff'].items()})
        for m, v in e["replays"].items():
            print("  replay", m, v)
        print("  quiet months", e["quiet_months"])
    (OUT / "warning_eval.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
