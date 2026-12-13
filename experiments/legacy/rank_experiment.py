"""Скрипт сравнивает LambdaMART и модель вероятности действия."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from solution import load_features, ndcg10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    x, keys, y = load_features(Path(args.data_dir) / "train.csv.gz", out / "train_features.pkl")
    for c in ("category", "location_id"):
        x[c] = x[c].fillna(-1).astype("int32").astype("category")
    is_active = pd.Series(y).groupby(keys.search_id, sort=False).transform("max").gt(0).to_numpy()
    train_mask = (keys.day < 4).to_numpy() & is_active
    valid_mask = (keys.day == 4).to_numpy() & is_active
    train_x, valid_x = x.loc[train_mask], x.loc[valid_mask]
    train_y, valid_y = y[train_mask].astype("int8"), y[valid_mask].astype("int8")
    train_keys, valid_keys = keys.loc[train_mask], keys.loc[valid_mask]
    train_groups = train_keys.groupby("search_id", sort=False).size().to_numpy()
    valid_groups = valid_keys.groupby("search_id", sort=False).size().to_numpy()
    print(f"active train: {len(train_x):,} rows / {len(train_groups):,} searches", flush=True)
    print(f"active valid: {len(valid_x):,} rows / {len(valid_groups):,} searches", flush=True)
    train_data = lgb.Dataset(train_x, label=train_y, group=train_groups, categorical_feature=["category", "location_id"])
    valid_data = lgb.Dataset(valid_x, label=valid_y, group=valid_groups, reference=train_data, categorical_feature=["category", "location_id"])
    params = {"objective": "lambdarank", "metric": "ndcg", "eval_at": [10], "label_gain": [0, 1, 2, 3], "learning_rate": 0.045, "num_leaves": 31, "min_data_in_leaf": 150, "feature_fraction": 0.85, "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0, "lambdarank_truncation_level": 15, "verbosity": -1, "num_threads": 8, "seed": 42}
    model = lgb.train(params, train_data, num_boost_round=800, valid_sets=[valid_data], callbacks=[lgb.early_stopping(80, verbose=True), lgb.log_evaluation(50)])
    pred = model.predict(valid_x, num_threads=8)
    baseline_model = lgb.Booster(model_file=str(out / "model_valid.txt"))
    click_pred = baseline_model.predict(valid_x, num_threads=8)
    scores = {"ranker": ndcg10(valid_keys, valid_y, pred), "click": ndcg10(valid_keys, valid_y, click_pred)}
    groups = valid_keys.search_id
    rank_a = pd.Series(pred).groupby(groups.to_numpy()).rank(pct=True).to_numpy()
    rank_b = pd.Series(click_pred).groupby(groups.to_numpy()).rank(pct=True).to_numpy()
    for w in (0.25, 0.5, 0.75):
        scores[f"blend_{w}"] = ndcg10(valid_keys, valid_y, w * rank_a + (1 - w) * rank_b)
    print(scores, flush=True)
    model.save_model(str(out / "ranker_valid.txt"))
    (out / "rank_metrics.json").write_text(json.dumps({**scores, "best_iteration": model.best_iteration}, indent=2))


if __name__ == "__main__":
    main()
