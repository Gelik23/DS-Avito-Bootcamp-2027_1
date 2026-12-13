"""Скрипт сравнивает сводные значения pctr повторных показов."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pctr_residual_experiment import ranks
from solution import load_features, ndcg10


def aggregates(keys: pd.DataFrame, base: pd.DataFrame,
               query_hash: np.ndarray) -> dict[str, np.ndarray]:
    ids = keys.search_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(ids)])
    groups = pd.DataFrame({
        "query": query_hash[starts],
        "location": base.location_id.astype("int32").to_numpy()[starts],
        "category": base.category.astype("int32").to_numpy()[starts],
    })
    group_id, _ = pd.factorize(pd.MultiIndex.from_frame(groups), sort=False)
    frame = pd.DataFrame({"group": np.repeat(group_id, sizes),
                          "item": keys.item_id.to_numpy(),
                          "pctr": base.pctr.to_numpy(),
                          "age": base.item_age_days.to_numpy()})
    grouped = frame.groupby(["group", "item"], sort=False).pctr
    result = {name: getattr(grouped, name)().reindex(
        pd.MultiIndex.from_frame(frame[["group", "item"]])).to_numpy()
        for name in ("mean", "median", "min", "max")}
    sorted_frame = frame.sort_values("age", kind="stable")
    older = sorted_frame.groupby(["group", "item"], sort=False).pctr.first()
    newer = sorted_frame.groupby(["group", "item"], sort=False).pctr.last()
    pairs = pd.MultiIndex.from_frame(frame[["group", "item"]])
    result["oldest"] = older.reindex(pairs).to_numpy()
    result["newest"] = newer.reindex(pairs).to_numpy()
    return result


def main() -> None:
    base, keys, y = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                  Path("outputs/train_features.pkl"))
    assert y is not None
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    query_hash = np.load("outputs/pctr_context/train_query_hash.npy")
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy, vb, qv = keys.loc[valid], y[valid], base.loc[valid], query_hash[valid]
        incumbent = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        scenarios = {"full": np.ones(len(vk), dtype=bool)}
        unique_ids = vk.search_id.drop_duplicates().to_numpy()
        for seed in (17, 29, 41):
            rng = np.random.default_rng(seed)
            chosen = set(rng.choice(unique_ids, size=len(unique_ids) // 3,
                                    replace=False))
            scenarios[f"third_{seed}"] = vk.search_id.isin(chosen).to_numpy()
        day_results = {}
        for label, take in scenarios.items():
            sk, sy, sb = vk.loc[take], vy[take], vb.loc[take]
            raw_rank = ranks(sb.pctr.to_numpy(), sk.search_id)
            variants = aggregates(sk, sb, qv[take])
            row = {"baseline": ndcg10(sk, sy, incumbent[take])}
            for name, value in variants.items():
                delta = ranks(value, sk.search_id) - raw_rank
                row[name] = ndcg10(sk, sy, incumbent[take] + 6 * delta)
            day_results[label] = row
            print(day, label, row, flush=True)
        results[str(day)] = day_results
        Path("outputs/pctr_context/temporal_aggregation_metrics.json").write_text(
            json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
