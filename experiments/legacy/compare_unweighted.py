"""Скрипт проверяет влияние веса контакта при обучении."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from solution import load_features, ndcg10


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--day", type=int, required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    out = Path(args.output_dir)
    x, keys, y = load_features(Path(args.data_dir) / "train.csv.gz", out / "train_features.pkl")
    for c in ("category", "location_id"):
        x[c] = x[c].fillna(-1).astype("int32").astype("category")
    tr, va = (keys.day < args.day).to_numpy(), (keys.day == args.day).to_numpy()
    tx, vx = x.loc[tr], x.loc[va]
    ty, vy = y[tr], y[va]
    vk = keys.loc[va]
    train = lgb.Dataset(tx, label=(ty > 0).astype("uint8"), categorical_feature=["category", "location_id"])
    valid = lgb.Dataset(vx, label=(vy > 0).astype("uint8"), reference=train, categorical_feature=["category", "location_id"])
    params = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.045, "num_leaves": 31, "min_data_in_leaf": 300, "feature_fraction": 0.85, "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0, "verbosity": -1, "num_threads": 8, "seed": 42}
    model = lgb.train(params, train, num_boost_round=500, valid_sets=[valid], callbacks=[lgb.early_stopping(80, verbose=False)])
    pred = model.predict(vx, num_threads=8)
    weighted = lgb.Booster(model_file=str(out / "model_valid.txt")).predict(vx, num_threads=8)
    ranker = lgb.Booster(model_file=str(out / "ranker_valid.txt")).predict(vx, num_threads=8)
    grp = vk.search_id.to_numpy()
    def pct(a):
        return pd.Series(a).groupby(grp).rank(pct=True).to_numpy()
    u, w, r = map(pct, (pred, weighted, ranker))
    results = {
        "unweighted": ndcg10(vk, vy, pred),
        "weighted": ndcg10(vk, vy, weighted),
        "unweighted_rank_mix": ndcg10(vk, vy, 0.75 * u + 0.25 * r),
        "weighted_rank_mix": ndcg10(vk, vy, 0.75 * w + 0.25 * r),
        "three_way": ndcg10(vk, vy, 0.375 * (u + w) + 0.25 * r),
        "unweighted_weighted": ndcg10(vk, vy, 0.5 * (u + w)),
        "best_iteration": model.best_iteration,
    }
    print(json.dumps(results, indent=2), flush=True)
    (out / "compare_unweighted.json").write_text(json.dumps(results, indent=2))
    model.save_model(str(out / "unweighted_valid.txt"))


if __name__ == "__main__":
    main()
