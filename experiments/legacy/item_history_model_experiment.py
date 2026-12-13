"""Скрипт проверяет модель с историей объявления."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from item_history_features import build_item_history
from pctr_residual_experiment import incumbent, ranks
from solution import load_features, ndcg10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    base, keys, y = load_features(args.data_dir / "train.csv.gz",
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    match = pd.read_pickle("outputs/text_matching/train_features.pkl")
    history = build_item_history(keys, y, base.pctr, Path("outputs/item_history_features.pkl"))
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    original = pd.concat([base, extra], axis=1)
    extended = pd.concat([original, history], axis=1)
    params = {
        "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.045,
        "num_leaves": 31, "min_data_in_leaf": 300, "feature_fraction": 0.85,
        "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0,
        "verbosity": -1, "num_threads": 8, "seed": 42,
    }
    results = {}
    for day in (3, 4):
        train = keys.day.lt(day).to_numpy()
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        dataset = lgb.Dataset(extended.loc[train], label=(y[train]>0).astype("uint8"),
                              weight=np.where(y[train]==3, 3.0, 1.0),
                              categorical_feature=["category", "location_id"])
        model = lgb.train(params, dataset, num_boost_round=109)
        model.save_model(f"outputs/item_history_model_day{day}.txt")
        new = ranks(model.predict(extended.loc[valid], num_threads=8), vk.search_id)
        old_model = lgb.Booster(model_file=f"outputs_v3_day3/model_valid.txt" if day == 3
                                else "outputs_v3/model_valid.txt")
        old = ranks(old_model.predict(original.loc[valid], num_threads=8), vk.search_id)
        current = incumbent(base, original, keys, y, valid, day)
        current += 0.05*ranks(match.loc[valid, "query_bigram_coverage"].to_numpy(), vk.search_id)
        result = {"current": ndcg10(vk, vy, current),
                  "new_model_only": ndcg10(vk, vy, new)}
        for alpha in (0.5, 1.0, 2.0):
            result[f"replace_weighted_{alpha}"] = ndcg10(
                vk, vy, current + 0.140625*alpha*(new-old))
        print(f"day {day}: {result}", flush=True)
        results[str(day)] = result
    Path("outputs/item_history_model_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
