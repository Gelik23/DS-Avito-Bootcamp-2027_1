"""Скрипт проверяет прибавку NDCG от текстового признака."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pctr_residual_experiment import incumbent, ranks
from solution import load_features


def per_search_ndcg(keys: pd.DataFrame, target: np.ndarray,
                    score: np.ndarray) -> np.ndarray:
    search, _ = pd.factorize(keys.search_id, sort=True)
    sizes = np.bincount(search)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    ranked = np.lexsort((keys.item_id.to_numpy(), -score, search))
    ideal = np.lexsort((-target, search))
    position = np.arange(len(target)) - np.repeat(starts, sizes)
    top = position < 10
    discount = 1 / np.log2(position[top] + 2)
    group = np.repeat(np.arange(len(sizes)), np.minimum(sizes, 10))
    actual = np.bincount(group, weights=target[ranked[top]] * discount,
                         minlength=len(sizes))
    optimum = np.bincount(group, weights=target[ideal[top]] * discount,
                          minlength=len(sizes))
    active = optimum > 0
    return actual[active] / optimum[active]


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
        bigram_rank = ranks(match.loc[valid, "query_bigram_coverage"].to_numpy(),
                            vk.search_id)
        before = per_search_ndcg(vk, vy, current)
        after = per_search_ndcg(vk, vy, current + 0.05 * bigram_rank)
        delta = after - before
        results[str(day)] = {
            "active_searches": len(delta),
            "baseline_ndcg": float(before.mean()),
            "bigram_bonus_ndcg": float(after.mean()),
            "uplift": float(delta.mean()),
            "paired_standard_error": float(delta.std(ddof=1) / np.sqrt(len(delta))),
        }
        print(f"day {day}: {results[str(day)]}", flush=True)
    Path("outputs/text_matching/direct_bonus_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
