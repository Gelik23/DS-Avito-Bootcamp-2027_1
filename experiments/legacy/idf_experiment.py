"""Скрипт проверяет совпадение слов с учетом их редкости."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from solution import load_features, ndcg10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--day", type=int, required=True)
    args = parser.parse_args()
    day = args.day
    out = Path("outputs")
    base, keys, target = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                       out / "train_features.pkl")
    text = pd.read_pickle(out / "extra_text_train.pkl")
    idf = pd.read_pickle(out / "idf_text_train.pkl")
    x = pd.concat([base, text, idf], axis=1)
    for column in ("category", "location_id"):
        x[column] = x[column].fillna(-1).astype("int32").astype("category")
    train_mask = keys.day.lt(day).to_numpy()
    valid_mask = keys.day.eq(day).to_numpy()
    tx, vx = x.loc[train_mask], x.loc[valid_mask]
    ty, vy = target[train_mask], target[valid_mask]
    valid_keys = keys.loc[valid_mask]
    params = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.045,
              "num_leaves": 31, "min_data_in_leaf": 300, "feature_fraction": 0.85,
              "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0,
              "verbosity": -1, "num_threads": 8, "seed": 42}
    results = {}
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
        pred = model.predict(vx, num_threads=8)
        predictions[name] = pred
        results[name] = {"ndcg": ndcg10(valid_keys, vy, pred),
                         "best_iteration": model.best_iteration}
        model.save_model(str(out / f"idf_{name}_day{day}.txt"))
        print(day, name, results[name], flush=True)

    ranker = lgb.Booster(model_file=f"outputs_v3{'_day3' if day == 3 else ''}/ranker_valid.txt")
    rank_pred = ranker.predict(base.loc[valid_mask].assign(
        category=x.loc[valid_mask, "category"], location_id=x.loc[valid_mask, "location_id"]),
        num_threads=8)
    group = valid_keys.search_id.to_numpy()
    pct = lambda p: pd.Series(p).groupby(group).rank(pct=True).to_numpy()
    mix = 0.375 * (pct(predictions["weighted"]) + pct(predictions["unweighted"])) + 0.25 * pct(rank_pred)
    results["three_way"] = ndcg10(valid_keys, vy, mix)
    print(day, "three_way", results["three_way"], flush=True)
    (out / f"idf_day{day}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
