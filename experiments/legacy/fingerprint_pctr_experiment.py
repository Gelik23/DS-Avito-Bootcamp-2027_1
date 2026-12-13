"""Скрипт проверяет pctr в почти одинаковых выдачах."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from buyer_feature_engineering import incumbent_with_bonuses
from pctr_residual_experiment import ranks
from solution import load_features, ndcg10
from text_extra import build_text_features
from text_matching import build_bigram_coverage


def mean_by_fingerprint(keys: pd.DataFrame, base: pd.DataFrame,
                        query_hash: np.ndarray, columns: list[str],
                        pctr_rank: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = keys.search_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(ids)])
    frame = pd.DataFrame({
        "query": query_hash[starts],
        "location": base.location_id.to_numpy()[starts],
        "category": base.category.astype("int32").to_numpy()[starts],
        "user_views": base.user_views_7d.to_numpy()[starts],
        "user_known": base.user_known.to_numpy()[starts],
        "logcat_median": base.user_logcat_median_view_price_7d.to_numpy()[starts],
        "logcat_views": base.user_logcat_views_7d.to_numpy()[starts],
    })
    if columns:
        group_id, _ = pd.factorize(pd.MultiIndex.from_frame(frame[columns]), sort=False)
    else:
        group_id = np.zeros(len(frame), dtype=np.int32)
    group_size = pd.Series(group_id).map(pd.Series(group_id).value_counts()).to_numpy()
    row_group = np.repeat(group_id, sizes)
    row_count = np.repeat(group_size, sizes)
    values = pd.DataFrame({"group": row_group, "item": keys.item_id.to_numpy(),
                           "pctr": base.pctr.to_numpy(), "rank": pctr_rank})
    mean = values.groupby(["group", "item"], sort=False).pctr.transform("mean").to_numpy()
    mean_rank = values.groupby(["group", "item"], sort=False)["rank"].transform("mean").to_numpy()
    return mean, mean_rank, row_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/fingerprint_pctr"))
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    source = args.data_dir / "train.csv.gz"
    base, keys, y = load_features(source, Path("outputs/train_features.pkl"))
    assert y is not None
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    extra = build_text_features(source, Path("outputs/extra_text_train.pkl"))
    bigram = pd.DataFrame({"query_bigram_coverage": build_bigram_coverage(
        source, Path("outputs/title_history/train_bigram.npy"))})
    query_hash = np.load("outputs/repeated_search/query_hash.npy")
    x = pd.concat([base, extra], axis=1)
    variants = {
        "item_only": [],
        "query_only": ["query"],
        "query_category": ["query", "category"],
        "query_location": ["query", "location", "category"],
        "query_location_views": ["query", "location", "category", "user_views", "user_known"],
    }
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        vb = base.loc[valid]
        current = incumbent_with_bonuses(base, x, keys, y, valid, day, bigram, extra)
        raw = vb.pctr.to_numpy()
        raw_rank = ranks(raw, vk.search_id)
        day_result = {"baseline": ndcg10(vk, vy, current),
                      "pctr": ndcg10(vk, vy, raw), "variants": {}}
        for name, columns in variants.items():
            mean, mean_rank, count = mean_by_fingerprint(vk, vb, query_hash[valid],
                                                         columns, raw_rank)
            difference = ranks(mean, vk.search_id) - raw_rank
            rank_difference = ranks(mean_rank, vk.search_id) - raw_rank
            trial = {"repeated_search_fraction": float(np.mean(count > 1)),
                     "pctr_mean": ndcg10(vk, vy, mean), "adjustments": {},
                     "rank_mean_adjustments": {}}
            for weight in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
                trial["adjustments"][str(weight)] = ndcg10(
                    vk, vy, current + weight * difference)
                if name == "query_location":
                    trial["rank_mean_adjustments"][str(weight)] = ndcg10(
                        vk, vy, current + weight * rank_difference)
            day_result["variants"][name] = trial
            print(f"day {day}, {name}: {trial}", flush=True)
        results[str(day)] = day_result
        (out / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
