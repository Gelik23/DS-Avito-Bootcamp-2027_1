"""Скрипт проверяет модель с временным изменением pctr."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pctr_residual_experiment import ranks
from solution import load_features, ndcg10
from text_extra import build_text_features


def main() -> None:
    out = Path("outputs/pctr_context")
    source = Path("/Users/angelinatitova/Downloads/train.csv.gz")
    base, keys, y = load_features(source, Path("outputs/train_features.pkl"))
    assert y is not None
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    extra = build_text_features(source, Path("outputs/extra_text_train.pkl"))
    context = pd.read_pickle(out / "train_fold3.pkl")
    latest = pd.read_pickle(out / "train_fold3_latest.pkl")
    x = pd.concat([base, extra, context, latest], axis=1)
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
        incumbent = np.load(out / f"incumbent_day{day}.npy")
        direct = incumbent + 4 * latest.loc[valid, "latest_delta"].to_numpy()
        dataset = lgb.Dataset(x.loc[train], label=(y[train] > 0).astype("uint8"),
                              weight=np.where(y[train] == 3, 3.0, 1.0),
                              categorical_feature=["category", "location_id"])
        model = lgb.train(params, dataset, num_boost_round=220)
        model.save_model(str(out / f"context_temporal_model_day{day}.txt"))
        pred = model.predict(x.loc[valid], num_threads=8)
        model_rank = ranks(pred, vk.search_id)
        results[str(day)] = {
            "baseline": ndcg10(vk, vy, incumbent),
            "direct": ndcg10(vk, vy, direct),
            "model": ndcg10(vk, vy, pred),
            "blend_25": ndcg10(vk, vy, .75 * direct + .25 * model_rank),
            "blend_50": ndcg10(vk, vy, .5 * direct + .5 * model_rank),
        }
        print(day, results[str(day)], flush=True)
        (out / "temporal_model_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
