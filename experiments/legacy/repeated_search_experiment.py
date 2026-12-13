"""Скрипт проверяет одинаковые наборы объявлений в разных выдачах."""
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


def repeated_set_features(keys: pd.DataFrame, pctr: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    ids = keys.search_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(ids)])
    item_hash = pd.util.hash_pandas_object(keys.item_id, index=False).to_numpy(dtype=np.uint64)
    signature = np.add.reduceat(item_hash, starts)
    group_day = keys.day.to_numpy()[starts]
    group_key = pd.MultiIndex.from_arrays([group_day, sizes, signature])
    set_id, _ = pd.factorize(group_key)
    set_count = pd.Series(set_id).map(pd.Series(set_id).value_counts()).to_numpy()
    row_set_id = np.repeat(set_id, sizes)
    row_set_count = np.repeat(set_count, sizes)
    frame = pd.DataFrame({"set_id": row_set_id, "item_id": keys.item_id.to_numpy(),
                          "pctr": pctr.to_numpy()})
    mean_pctr = frame.groupby(["set_id", "item_id"], sort=False).pctr.transform("mean").to_numpy()
    return mean_pctr, row_set_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/repeated_search"))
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
    x = pd.concat([base, extra], axis=1)
    mean_pctr, set_count = repeated_set_features(keys, base.pctr)
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        current = incumbent_with_bonuses(base, x, keys, y, valid, day, bigram, extra)
        raw_rank = ranks(base.loc[valid, "pctr"].to_numpy(), vk.search_id)
        mean_rank = ranks(mean_pctr[valid], vk.search_id)
        difference = mean_rank - raw_rank
        repeated = set_count[valid] > 1
        day_result = {
            "baseline": ndcg10(vk, vy, current),
            "repeated_search_fraction": float(repeated.mean()),
            "pctr_raw_repeated": ndcg10(vk.loc[repeated], vy[repeated],
                                          base.loc[valid, "pctr"].to_numpy()[repeated]),
            "pctr_averaged_repeated": ndcg10(vk.loc[repeated], vy[repeated],
                                               mean_pctr[valid][repeated]),
            "adjustments": {},
        }
        for weight in (0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
            day_result["adjustments"][str(weight)] = ndcg10(
                vk, vy, current + weight * difference)
        results[str(day)] = day_result
        (out / "metrics.json").write_text(json.dumps(results, indent=2))
        print(f"day {day}: {day_result}", flush=True)


if __name__ == "__main__":
    main()
