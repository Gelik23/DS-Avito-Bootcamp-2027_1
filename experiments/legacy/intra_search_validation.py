"""Скрипт проверяет признаки сравнения объявлений внутри выдачи."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from intra_search_features import build_intra_search
from solution import load_features, ndcg10


def rank(values: np.ndarray, ids: pd.Series) -> np.ndarray:
    return pd.Series(values).groupby(ids.to_numpy(), sort=False).rank(pct=True).to_numpy()


def main() -> None:
    base, keys, y = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    cache = Path("outputs/intra_search_train.pkl")
    intra = pd.read_pickle(cache) if cache.exists() else build_intra_search(base, keys)
    if not cache.exists():
        intra.to_pickle(cache)
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra, intra], axis=1)
    active = pd.Series(y).groupby(keys.search_id.to_numpy(), sort=False).transform("max").gt(0).to_numpy()
    results = {}
    for day in (3, 4):
        train = keys.day.lt(day).to_numpy() & active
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
        model.save_model(f"outputs/intra_search_day{day}.txt")
        vk, vy = keys.loc[valid], y[valid]
        old = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        row = {"old": ndcg10(vk, vy, old), "train_rows": int(train.sum())}
        for iteration in (120, 180, 250):
            pred = model.predict(x.loc[valid], num_iteration=iteration, num_threads=8)
            pr = rank(pred, vk.search_id)
            row[f"standalone_{iteration}"] = ndcg10(vk, vy, pr)
            for weight in (0.1, 0.2, 0.3):
                row[f"blend_{iteration}_{weight}"] = ndcg10(vk, vy, old + weight * pr)
            np.save(f"outputs/intra_search_pred_day{day}_{iteration}.npy", pred)
        results[str(day)] = row
        print(day, row, flush=True)
    Path("outputs/intra_search_validation.json").write_text(json.dumps(results, indent=2),
                                                               encoding="utf-8")


if __name__ == "__main__":
    main()
