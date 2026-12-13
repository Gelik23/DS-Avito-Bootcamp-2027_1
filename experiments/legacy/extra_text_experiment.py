"""Скрипт проверяет дополнительные признаки совпадения запроса и заголовка."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from solution import load_features, ndcg10
from text_extra import build_text_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--day", type=int, default=4)
    args = parser.parse_args()
    source = Path(args.data_dir) / "train.csv.gz"
    out = Path(args.output_dir)
    x, keys, y = load_features(source, out / "train_features.pkl")
    extra = build_text_features(source, out / "extra_text_train.pkl")
    assert len(x) == len(extra)
    x = pd.concat([x, extra], axis=1)
    for c in ("category", "location_id"):
        x[c] = x[c].fillna(-1).astype("int32").astype("category")
    tr, va = (keys.day < args.day).to_numpy(), (keys.day == args.day).to_numpy()
    tx, vx = x.loc[tr], x.loc[va]
    ty, vy = y[tr], y[va]
    params = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.045, "num_leaves": 31, "min_data_in_leaf": 300, "feature_fraction": 0.85, "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0, "verbosity": -1, "num_threads": 8, "seed": 42}
    results = {}
    for name, weight in (("unweighted", 1), ("contact_weighted", 3)):
        wtr = np.where(ty == 3, weight, 1.)
        wva = np.where(vy == 3, weight, 1.)
        train = lgb.Dataset(tx, label=(ty > 0).astype("uint8"), weight=wtr, categorical_feature=["category", "location_id"])
        valid = lgb.Dataset(vx, label=(vy > 0).astype("uint8"), weight=wva, reference=train, categorical_feature=["category", "location_id"])
        model = lgb.train(params, train, num_boost_round=500, valid_sets=[valid], callbacks=[lgb.early_stopping(80, verbose=False)])
        pred = model.predict(vx, num_threads=8)
        results[name] = {"ndcg": ndcg10(keys.loc[va], vy, pred), "best_iteration": model.best_iteration}
        model.save_model(str(out / f"extra_{name}_day{args.day}.txt"))
        print(name, results[name], flush=True)
    (out / f"extra_text_day{args.day}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
