"""Скрипт проверяет признаки похожих объявлений и редких слов."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from intra_search_validation import rank
from solution import load_features, ndcg10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drop-day", action="store_true")
    args = parser.parse_args()
    suffix = "_no_day" if args.drop_day else ""
    base, keys, y = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    rare = pd.read_pickle("outputs/rare_query_match_train.pkl")
    peer = pd.read_pickle("outputs/similar_candidate_train.pkl")
    latest = pd.read_pickle("outputs/pctr_context/train_fold3_latest.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra, rare, peer], axis=1)
    if args.drop_day:
        x = x.drop(columns=["day"])
    results = {}
    for day in (3, 4):
        train = keys.day.lt(day).to_numpy()
        valid = keys.day.eq(day).to_numpy()
        dataset = lgb.Dataset(x.loc[train], label=(y[train] > 0).astype("uint8"),
                              weight=np.where(y[train] == 3, 3.0, 1.0),
                              categorical_feature=["category", "location_id"])
        model = lgb.train({"objective": "binary", "metric": "None", "learning_rate": 0.045,
                           "num_leaves": 31, "min_data_in_leaf": 300,
                           "feature_fraction": 0.85, "bagging_fraction": 0.85,
                           "bagging_freq": 1, "lambda_l2": 10.0,
                           "num_threads": 8, "verbosity": -1, "seed": 42},
                          dataset, num_boost_round=250)
        model.save_model(f"outputs/similar_candidate_day{day}{suffix}.txt")
        vk, vy = keys.loc[valid], y[valid]
        old = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        delta = latest.loc[valid, "latest_delta"].to_numpy()
        row = {"old": ndcg10(vk, vy, old),
               "old_latest": ndcg10(vk, vy, old + 4.0 * delta)}
        for iteration in (120, 180, 250):
            pred = model.predict(x.loc[valid], num_iteration=iteration, num_threads=8)
            pr = rank(pred, vk.search_id)
            row[f"standalone_{iteration}"] = ndcg10(vk, vy, pr)
            for weight in (0.1, 0.2, 0.3):
                row[f"blend_{iteration}_{weight}"] = ndcg10(vk, vy, old + weight * pr)
                row[f"blend_latest_{iteration}_{weight}"] = ndcg10(
                    vk, vy, old + 4.0 * delta + weight * pr)
            np.save(f"outputs/similar_candidate_pred_day{day}_{iteration}{suffix}.npy", pred)
        results[str(day)] = row
        print(day, row, flush=True)
    Path(f"outputs/similar_candidate_validation{suffix}.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
