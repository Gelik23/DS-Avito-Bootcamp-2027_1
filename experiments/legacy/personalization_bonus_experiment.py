"""Скрипт проверяет поправку за прошлые просмотры объявления покупателем."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pctr_residual_experiment import incumbent, ranks
from solution import load_features, ndcg10
from text_bonus_validation import per_search_ndcg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    base, keys, y = load_features(args.data_dir / "train.csv.gz",
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    match = pd.read_pickle("outputs/text_matching/train_features.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra], axis=1)
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        current = incumbent(base, x, keys, y, valid, day)
        current += 0.05*ranks(match.loc[valid, "query_bigram_coverage"].to_numpy(), vk.search_id)
        views = base.loc[valid, "user_item_views_7d"].fillna(0).to_numpy()
        hours = base.loc[valid, "user_item_hours_since_view"].to_numpy()
        seen = (views > 0).astype("float64")
        recent = seen*np.exp(-np.nan_to_num(hours, nan=np.inf)/48)
        log_views = np.log1p(views)
        candidates = {
            "seen_0.02": current+0.02*seen,
            "seen_0.05": current+0.05*seen,
            "seen_0.10": current+0.10*seen,
            "seen_0.20": current+0.20*seen,
            "recent_0.05": current+0.05*recent,
            "recent_0.10": current+0.10*recent,
            "recent_0.20": current+0.20*recent,
            "views_0.05": current+0.05*log_views,
            "views_0.10": current+0.10*log_views,
        }
        before = per_search_ndcg(vk, vy, current)
        result = {"current": float(before.mean()), "seen_rows": int(seen.sum()),
                  "variants": {}}
        for name, score in candidates.items():
            after = per_search_ndcg(vk, vy, score)
            delta = after-before
            result["variants"][name] = {
                "ndcg": float(after.mean()), "delta": float(delta.mean()),
                "paired_standard_error": float(delta.std(ddof=1)/np.sqrt(len(delta))),
            }
        print(f"day {day}: {result}", flush=True)
        results[str(day)] = result
    output = Path("outputs/personalization_bonus_metrics.json")
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
