"""Скрипт проверяет, помогают ли более крупные деревья модели."""
from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from solution import load_features, ndcg10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--day", type=int, required=True)
    parser.add_argument("--leaves", type=int, required=True)
    args = parser.parse_args()
    day, leaves = args.day, args.leaves
    model_dir = Path("outputs_v3_day3" if day == 3 else "outputs_v3")
    base, keys, target = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                       Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra], axis=1)
    train_mask = keys.day.lt(day).to_numpy()
    valid_mask = keys.day.eq(day).to_numpy()
    tx, vx = x.loc[train_mask], x.loc[valid_mask]
    ty, vy = target[train_mask], target[valid_mask]
    valid_keys = keys.loc[valid_mask]
    group = valid_keys.search_id.to_numpy()

    def percentile(score: np.ndarray) -> np.ndarray:
        return pd.Series(score).groupby(group).rank(pct=True).to_numpy()

    params = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.045,
              "num_leaves": leaves, "min_data_in_leaf": 300, "feature_fraction": 0.85,
              "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0,
              "verbosity": -1, "num_threads": 8, "seed": 42}
    predictions = {}
    for name, weight in (("weighted", 3), ("unweighted", 1)):
        train = lgb.Dataset(tx, label=(ty > 0).astype("uint8"),
                            weight=np.where(ty == 3, weight, 1.0),
                            categorical_feature=["category", "location_id"])
        valid = lgb.Dataset(vx, label=(vy > 0).astype("uint8"),
                            weight=np.where(vy == 3, weight, 1.0),
                            reference=train, categorical_feature=["category", "location_id"])
        model = lgb.train(params, train, num_boost_round=500, valid_sets=[valid],
                          callbacks=[lgb.early_stopping(80, verbose=False)])
        predictions[name] = model.predict(vx, num_threads=8)
        print(f"day {day}, leaves {leaves}, {name}: trees {model.best_iteration}, NDCG {ndcg10(valid_keys, vy, predictions[name]):.8f}", flush=True)
        model.save_model(f"outputs/capacity_{leaves}_{name}_day{day}.txt")
    ranker = lgb.Booster(model_file=str(model_dir / "ranker_valid.txt"))
    rank = ranker.predict(base.loc[valid_mask], num_threads=8)
    score = 0.375 * (percentile(predictions["weighted"]) + percentile(predictions["unweighted"])) + 0.25 * percentile(rank)
    print(f"day {day}, leaves {leaves}, three-way NDCG {ndcg10(valid_keys, vy, score):.8f}", flush=True)
    regressor = lgb.Booster(model_file=f"outputs/gain_regression_day{day}.txt")
    reg_rank = percentile(regressor.predict(vx, num_threads=8))
    print(f"day {day}, leaves {leaves}, with regression {ndcg10(valid_keys, vy, 0.75 * score + 0.25 * reg_rank):.8f}", flush=True)


if __name__ == "__main__":
    main()
