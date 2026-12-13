"""Скрипт проверяет признаки pctr на полной и уменьшенной выборке."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fingerprint_pctr_experiment import mean_by_fingerprint
from pctr_residual_experiment import ranks
from solution import load_features, ndcg10


def corrections(keys: pd.DataFrame, base: pd.DataFrame,
                query_hash: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    raw_rank = ranks(base.pctr.to_numpy(), keys.search_id)
    query_mean, _, query_count = mean_by_fingerprint(
        keys, base, query_hash, ["query", "location", "category"], raw_rank)
    item_mean, _, _ = mean_by_fingerprint(keys, base, query_hash, [], raw_rank)
    return (ranks(query_mean, keys.search_id) - raw_rank,
            ranks(item_mean, keys.search_id) - raw_rank,
            float(np.mean(query_count > 1)))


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
        vk, vy = keys.loc[valid], y[valid]
        vb, qv = base.loc[valid], query_hash[valid]
        incumbent = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        query_delta, item_delta, coverage = corrections(vk, vb, qv)
        full = {"baseline": ndcg10(vk, vy, incumbent),
                "repeated_search_fraction": coverage, "combinations": {}}
        for a in (3.0, 4.0, 5.0, 6.0):
            for b in (0.0, 1.0, 2.0):
                full["combinations"][f"query_{a}_item_{b}"] = ndcg10(
                    vk, vy, incumbent + a * query_delta + b * item_delta)
        density = []
        unique_ids = vk.search_id.drop_duplicates().to_numpy()
        for seed in (17, 29, 41):
            rng = np.random.default_rng(seed)
            chosen = set(rng.choice(unique_ids, size=len(unique_ids) // 3,
                                    replace=False))
            take = vk.search_id.isin(chosen).to_numpy()
            sk, sy, sb = vk.loc[take], vy[take], vb.loc[take]
            q_delta, i_delta, subcoverage = corrections(sk, sb, qv[take])
            score = incumbent[take]
            density.append({"seed": seed, "rows": int(take.sum()),
                            "repeated_search_fraction": subcoverage,
                            "baseline": ndcg10(sk, sy, score),
                            "query_6": ndcg10(sk, sy, score + 6 * q_delta),
                            "query_5_item_1": ndcg10(sk, sy, score + 5 * q_delta + i_delta)})
        results[str(day)] = {"full": full, "test_density": density}
        print(f"day {day}, full best: {max(full['combinations'].items(),key=lambda z:z[1])}", flush=True)
        print(f"day {day}, test density: {density}", flush=True)
        Path("outputs/pctr_context/density_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
