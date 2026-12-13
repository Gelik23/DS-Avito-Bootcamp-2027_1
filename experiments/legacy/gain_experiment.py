"""Скрипт сравнивает прямой прогноз метки с ансамблем моделей."""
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
    parser.add_argument("--objective", choices=["regression", "poisson", "both"], default="both")
    args = parser.parse_args()
    day = args.day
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

    weighted = lgb.Booster(model_file=str(model_dir / "model_valid.txt"))
    unweighted = lgb.Booster(model_file=str(model_dir / "unweighted_valid.txt"))
    ranker = lgb.Booster(model_file=str(model_dir / "ranker_valid.txt"))
    baseline = (0.375 * (percentile(weighted.predict(vx, num_threads=8)) +
                         percentile(unweighted.predict(vx, num_threads=8))) +
                0.25 * percentile(ranker.predict(base.loc[valid_mask], num_threads=8)))
    print(f"day {day}: baseline {ndcg10(valid_keys, vy, baseline):.8f}", flush=True)

    objectives = ("regression", "poisson") if args.objective == "both" else (args.objective,)
    for objective in objectives:
        params = {"objective": objective, "metric": "l2" if objective == "regression" else "poisson",
                  "learning_rate": 0.045, "num_leaves": 31, "min_data_in_leaf": 300,
                  "feature_fraction": 0.85, "bagging_fraction": 0.85, "bagging_freq": 1,
                  "lambda_l2": 10.0, "verbosity": -1, "num_threads": 8, "seed": 42}
        train = lgb.Dataset(tx, label=ty.astype("float32"),
                            categorical_feature=["category", "location_id"])
        valid = lgb.Dataset(vx, label=vy.astype("float32"), reference=train,
                            categorical_feature=["category", "location_id"])
        model = lgb.train(params, train, num_boost_round=500, valid_sets=[valid],
                          callbacks=[lgb.early_stopping(80, verbose=False)])
        prediction = model.predict(vx, num_threads=8)
        rank = percentile(prediction)
        print(f"day {day}: {objective} trees {model.best_iteration}, alone {ndcg10(valid_keys, vy, prediction):.8f}", flush=True)
        for weight in (0.1, 0.25, 0.5):
            mixture = (1 - weight) * baseline + weight * rank
            print(f"day {day}: {objective} mix {weight} -> {ndcg10(valid_keys, vy, mixture):.8f}", flush=True)
        model.save_model(f"outputs/gain_{objective}_day{day}.txt")


if __name__ == "__main__":
    main()
