"""Скрипт проверяет, помогают ли окончания цены ранжированию."""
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/price_digits"))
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
    price = np.rint(base.price.fillna(0).clip(lower=0).to_numpy()).astype("int64")
    trailing = np.zeros(len(price), dtype="float32")
    for power in (10, 100, 1000, 10000, 100000):
        trailing += ((price > 0) & (price % power == 0)).astype("float32")
    signals = {
        "trailing_zeros": trailing,
        "multiple_of_100": (price > 0) & (price % 100 == 0),
        "multiple_of_1000": (price > 0) & (price % 1000 == 0),
        "ends_in_9": (price > 0) & (price % 10 == 9),
        "ends_in_99": (price > 0) & (price % 100 == 99),
    }
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        current = incumbent_with_bonuses(base, x, keys, y, valid, day, bigram, extra)
        baseline = ndcg10(vk, vy, current)
        day_result = {"baseline": baseline, "signals": {}}
        for name, value in signals.items():
            signal_rank = ranks(value[valid].astype("float32"), vk.search_id)
            day_result["signals"][name] = {}
            for weight in (-0.1, -0.05, -0.02, 0.02, 0.05, 0.1):
                day_result["signals"][name][str(weight)] = ndcg10(
                    vk, vy, current + weight * signal_rank)
        results[str(day)] = day_result
        (out / "metrics.json").write_text(json.dumps(results, indent=2))
        print(f"day {day}: baseline {baseline:.8f}; "
              f"best {max((v, k, w) for k, s in day_result['signals'].items() for w, v in s.items())}",
              flush=True)


if __name__ == "__main__":
    main()
