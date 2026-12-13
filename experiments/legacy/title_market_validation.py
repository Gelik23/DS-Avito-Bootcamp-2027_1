"""Скрипт проверяет признаки цены, pctr и возраста по заголовку."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from intra_search_validation import rank
from solution import load_features, ndcg10


def enrich(base: pd.DataFrame, keys: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    result = market.copy()
    result["log_price_minus_title_expected"] = (np.log1p(base.price.clip(lower=0)).to_numpy()
                                                 - market.title_expected_log_price.to_numpy())
    result["pctr_minus_title_expected"] = (base.pctr.to_numpy()
                                            - market.title_expected_pctr.to_numpy())
    result["log_age_minus_title_expected"] = (np.log1p(base.item_age_days.clip(lower=0)).to_numpy()
                                               - market.title_expected_log_age.to_numpy())
    for column in ("title_expected_log_price", "title_expected_pctr"):
        value = result[column]
        result[column + "_search_rank"] = value.groupby(
            keys.search_id.to_numpy(), sort=False).rank(pct=True).to_numpy(dtype=np.float32)
    return result.astype("float32")


def main() -> None:
    base, keys, y = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    market = enrich(base, keys, pd.read_pickle("outputs/title_market_train.pkl"))
    latest = pd.read_pickle("outputs/pctr_context/train_fold3_latest.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra, market], axis=1)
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
        model.save_model(f"outputs/title_market_day{day}.txt")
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
            np.save(f"outputs/title_market_pred_day{day}_{iteration}.npy", pred)
        results[str(day)] = row
        print(day, row, flush=True)
    Path("outputs/title_market_validation.json").write_text(json.dumps(results, indent=2),
                                                               encoding="utf-8")


if __name__ == "__main__":
    main()
