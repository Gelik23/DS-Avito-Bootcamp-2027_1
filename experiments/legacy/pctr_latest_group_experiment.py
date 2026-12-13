"""Скрипт сравнивает способы группировки для последнего pctr."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pctr_residual_experiment import ranks
from solution import load_features, ndcg10


def latest_delta(keys: pd.DataFrame, base: pd.DataFrame,
                 query_hash: np.ndarray, scope: str) -> tuple[np.ndarray, float]:
    ids = keys.search_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(ids)])
    group_table = pd.DataFrame({
        "query": query_hash[starts],
        "location": base.location_id.astype("int32").to_numpy()[starts],
        "category": base.category.astype("int32").to_numpy()[starts],
    })
    columns = {"item_only": [], "query": ["query"],
               "query_category": ["query", "category"],
               "query_location": ["query", "location", "category"]}[scope]
    if columns:
        group_id, _ = pd.factorize(pd.MultiIndex.from_frame(group_table[columns]),
                                   sort=False)
    else:
        group_id = np.zeros(len(starts), dtype=np.int32)
    frame = pd.DataFrame({"group": np.repeat(group_id, sizes),
                          "item": keys.item_id.to_numpy(),
                          "pctr": base.pctr.to_numpy(),
                          "age": base.item_age_days.to_numpy()})
    pairs = pd.MultiIndex.from_frame(frame[["group", "item"]])
    newest = frame.sort_values("age", kind="stable").groupby(
        ["group", "item"], sort=False).pctr.last().reindex(pairs).to_numpy()
    count = frame.groupby(["group", "item"], sort=False).pctr.size().reindex(
        pairs).to_numpy()
    return (ranks(newest, keys.search_id) - ranks(base.pctr.to_numpy(), keys.search_id),
            float(np.mean(count > 1)))


def main() -> None:
    source = Path("/Users/angelinatitova/Downloads/train.csv.gz")
    base, keys, y = load_features(source, Path("outputs/train_features.pkl"))
    assert y is not None
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    query_hash = np.load("outputs/pctr_context/train_query_hash.npy")
    fold = (pd.util.hash_pandas_object(keys.search_id, index=False)
            .to_numpy(dtype=np.uint64) % np.uint64(3)).astype(np.uint8)
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        incumbent = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        variants = {}
        coverage = {}
        for scope in ("item_only", "query", "query_category", "query_location"):
            delta = np.empty(valid.sum(), dtype=np.float32)
            cov = []
            for part in range(3):
                take = valid & (fold == part)
                part_delta, part_cov = latest_delta(keys.loc[take], base.loc[take],
                                                   query_hash[take], scope)
                delta[fold[valid] == part] = part_delta
                cov.append(part_cov)
            variants[scope] = delta
            coverage[scope] = cov
        row = {"baseline": ndcg10(vk, vy, incumbent), "coverage": coverage}
        for scope, delta in variants.items():
            np.save(f"outputs/pctr_context/{scope}_latest_fold_day{day}.npy", delta)
            for weight in (3.0, 4.0, 5.0):
                row[f"{scope}_{weight}"] = ndcg10(vk, vy, incumbent + weight * delta)
        for item_weight in (0.25, 0.5, 1.0):
            row[f"query_location_4_plus_item_{item_weight}"] = ndcg10(
                vk, vy, incumbent + 4 * variants["query_location"]
                + item_weight * variants["item_only"])
        results[str(day)] = row
        print(day, row, flush=True)
        Path("outputs/pctr_context/latest_group_metrics.json").write_text(
            json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
