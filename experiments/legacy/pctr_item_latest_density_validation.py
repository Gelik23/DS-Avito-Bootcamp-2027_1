"""Скрипт проверяет пользу последнего pctr объявления на уменьшенных выборках."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pctr_latest_group_experiment import latest_delta
from solution import load_features, ndcg10


def main() -> None:
    source = Path("/Users/angelinatitova/Downloads/train.csv.gz")
    base, keys, y = load_features(source, Path("outputs/train_features.pkl"))
    assert y is not None
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    query_hash = np.load("outputs/pctr_context/train_query_hash.npy")
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy, vb, qv = keys.loc[valid], y[valid], base.loc[valid], query_hash[valid]
        incumbent = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        unique_ids = vk.search_id.drop_duplicates().to_numpy()
        trials = []
        for seed in (17, 29, 41, 53, 67):
            rng = np.random.default_rng(seed)
            chosen = set(rng.choice(unique_ids, size=len(unique_ids) // 3,
                                    replace=False))
            take = vk.search_id.isin(chosen).to_numpy()
            sk, sy, sb = vk.loc[take], vy[take], vb.loc[take]
            q, q_coverage = latest_delta(sk, sb, qv[take], "query_location")
            item, item_coverage = latest_delta(sk, sb, qv[take], "item_only")
            current = incumbent[take] + 4 * q
            row = {"seed": seed, "rows": int(take.sum()),
                   "query_coverage": q_coverage, "item_coverage": item_coverage,
                   "query_only": ndcg10(sk, sy, current)}
            for weight in (0.5, 1.0, 1.5):
                value = ndcg10(sk, sy, current + weight * item)
                row[f"item_{weight}"] = value
                row[f"gain_{weight}"] = value - row["query_only"]
                gated = ndcg10(sk, sy, current + weight * item * (q == 0))
                row[f"gated_{weight}"] = gated
                row[f"gated_gain_{weight}"] = gated - row["query_only"]
            trials.append(row)
            print(day, row, flush=True)
        results[str(day)] = trials
        Path("outputs/pctr_context/item_latest_density_metrics.json").write_text(
            json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
