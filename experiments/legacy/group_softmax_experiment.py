"""Скрипт проверяет групповую softmax-модель на временной выборке."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from solution import load_features, ndcg10


def percentile(values: np.ndarray, ids: pd.Series) -> np.ndarray:
    return pd.Series(values).groupby(ids.to_numpy(), sort=False).rank(pct=True).to_numpy()


def prepare_labels(y: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    group = np.repeat(np.arange(len(sizes)), sizes)
    count3 = np.bincount(group, weights=(y == 3), minlength=len(sizes)).astype("int32")
    count1 = np.bincount(group, weights=(y == 1), minlength=len(sizes)).astype("int32")
    discount = 1.0 / np.log2(np.arange(2, 12))
    prefix = np.r_[0.0, np.cumsum(discount)]
    p3 = prefix[np.minimum(count3, 10)]
    ideal = 2.0 * p3 + prefix[np.minimum(count3 + count1, 10)]
    if not np.all(ideal > 0):
        raise ValueError("Training set contains a search without an action")
    target = y.astype("float64") / ideal[group]
    mass = np.bincount(group, weights=target, minlength=len(sizes))[group]
    return target, mass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", type=int, required=True, choices=[3, 4])
    parser.add_argument("--rounds", type=int, default=210)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    day = args.day
    base, keys, y = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra], axis=1)
    ids = keys.search_id.to_numpy()
    active = pd.Series(y).groupby(ids, sort=False).transform("max").gt(0).to_numpy()
    selected = np.flatnonzero(keys.day.lt(day).to_numpy() & active)
    selected = selected[np.argsort(ids[selected], kind="stable")]
    sizes = keys.iloc[selected].groupby("search_id", sort=False).size().to_numpy()
    target, mass = prepare_labels(y[selected], sizes)
    group = np.repeat(np.arange(len(sizes)), sizes)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]

    def objective(pred: np.ndarray, dataset: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        exp = np.exp(np.clip(pred, -25.0, 25.0))
        denom = np.add.reduceat(exp, starts)[group]
        probability = exp / denom
        gradient = mass * probability - target
        hessian = mass * probability * (1.0 - probability) + 1e-6
        return gradient, hessian

    params = {
        "objective": objective, "metric": "None", "learning_rate": 0.058,
        "num_leaves": 18, "min_data_in_leaf": 300, "lambda_l2": 3.0,
        "feature_fraction": 0.74, "verbosity": -1,
        "num_threads": args.threads, "seed": 42,
    }
    dataset = lgb.Dataset(x.iloc[selected], label=y[selected],
                          categorical_feature=["category", "location_id"],
                          free_raw_data=False)
    model = lgb.train(params, dataset, num_boost_round=args.rounds)
    valid = keys.day.eq(day).to_numpy()
    vk, vy = keys.loc[valid], y[valid]
    old = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
    if len(old) != len(vk):
        raise ValueError("Incumbent predictions are not aligned to holdout")
    result = {"day": day, "train_rows": int(len(selected)),
              "active_searches": int(len(sizes)),
              "incumbent": ndcg10(vk, vy, old)}
    for iteration in sorted({min(100, args.rounds), min(160, args.rounds), args.rounds}):
        predicted = model.predict(x.loc[valid], num_iteration=iteration,
                                  num_threads=args.threads)
        rank = percentile(predicted, vk.search_id)
        result[f"softmax_{iteration}"] = ndcg10(vk, vy, rank)
        for weight in (0.05, 0.1, 0.2, 0.3):
            result[f"blend_{iteration}_{weight}"] = ndcg10(vk, vy, old + weight * rank)
    output = Path(f"outputs/group_softmax_day{day}.json")
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    model.save_model(f"outputs/group_softmax_day{day}.txt")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
