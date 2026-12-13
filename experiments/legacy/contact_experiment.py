"""Скрипт проверяет отдельную модель вероятности контакта."""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from solution import load_features, ndcg10


def run(day: int, x: pd.DataFrame, base: pd.DataFrame,
        keys: pd.DataFrame, target: np.ndarray) -> None:
    model_dir = Path("outputs_v3_day3" if day == 3 else "outputs_v3")
    train_positive = keys.day.lt(day).to_numpy() & (target > 0)
    valid_positive = keys.day.eq(day).to_numpy() & (target > 0)
    valid = keys.day.eq(day).to_numpy()
    valid_x = x.loc[valid]
    valid_keys = keys.loc[valid]
    valid_y = target[valid]
    params = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.03,
              "num_leaves": 15, "min_data_in_leaf": 80, "feature_fraction": 0.9,
              "bagging_fraction": 0.9, "bagging_freq": 1, "lambda_l2": 20.0,
              "verbosity": -1, "num_threads": 8, "seed": 42}
    train_data = lgb.Dataset(x.loc[train_positive], label=(target[train_positive] == 3).astype("uint8"),
                             categorical_feature=["category", "location_id"])
    valid_data = lgb.Dataset(x.loc[valid_positive], label=(target[valid_positive] == 3).astype("uint8"),
                             reference=train_data, categorical_feature=["category", "location_id"])
    contact_model = lgb.train(params, train_data, num_boost_round=500,
                              valid_sets=[valid_data],
                              callbacks=[lgb.early_stopping(70, verbose=False)])
    contact_model.save_model(f"outputs/contact_day{day}.txt")
    contact_probability = contact_model.predict(valid_x, num_threads=8)

    unweighted = lgb.Booster(model_file=str(model_dir / "unweighted_valid.txt"))
    weighted = lgb.Booster(model_file=str(model_dir / "model_valid.txt"))
    ranker = lgb.Booster(model_file=str(model_dir / "ranker_valid.txt"))
    p_click = unweighted.predict(valid_x, num_threads=8)
    p_weighted = weighted.predict(valid_x, num_threads=8)
    rank = ranker.predict(base.loc[valid], num_threads=8)
    group = valid_keys.search_id.to_numpy()

    def percentile(score: np.ndarray) -> np.ndarray:
        return pd.Series(score).groupby(group).rank(pct=True).to_numpy()

    baseline = 0.375 * (percentile(p_click) + percentile(p_weighted)) + 0.25 * percentile(rank)
    expected_gain = p_click * (1 + 2 * contact_probability)
    expected_rank = percentile(expected_gain)
    print(f"day {day}: contact train {train_positive.sum()}, valid {valid_positive.sum()}, best trees {contact_model.best_iteration}", flush=True)
    print(f"day {day}: baseline {ndcg10(valid_keys, valid_y, baseline):.8f}", flush=True)
    print(f"day {day}: expected gain {ndcg10(valid_keys, valid_y, expected_gain):.8f}", flush=True)
    for weight in (0.1, 0.25, 0.5):
        mixture = (1 - weight) * baseline + weight * expected_rank
        print(f"day {day}: mix weight {weight} -> {ndcg10(valid_keys, valid_y, mixture):.8f}", flush=True)


def main() -> None:
    base, keys, target = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                       Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra], axis=1)
    for day in (3, 4):
        run(day, x, base, keys, target)


if __name__ == "__main__":
    main()
