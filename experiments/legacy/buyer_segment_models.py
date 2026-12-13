"""Скрипт сравнивает модели для покупателей с историей просмотров и без нее."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from buyer_feature_engineering import incumbent_with_bonuses
from pctr_residual_experiment import ranks
from solution import load_features, ndcg10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    output = Path("outputs/buyer_features")
    output.mkdir(parents=True, exist_ok=True)
    base, keys, y = load_features(args.data_dir / "train.csv.gz",
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    matching = pd.read_pickle("outputs/text_matching/train_features.pkl")
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra], axis=1)
    params = {
        "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.045,
        "num_leaves": 31, "min_data_in_leaf": 300, "feature_fraction": 0.85,
        "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0,
        "verbosity": -1, "num_threads": args.threads, "seed": 42,
    }
    outcome = {}
    has_history = base.user_history_present.fillna(0).to_numpy() > 0
    for day in (3, 4):
        train = keys.day.lt(day).to_numpy()
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        current = incumbent_with_bonuses(base, x, keys, y, valid, day, matching, extra)
        control = lgb.Booster(model_file=str(output / f"control_day{day}.txt"))
        control_pred = control.predict(x.loc[valid], num_threads=args.threads)
        results = {"ensemble": ndcg10(vk, vy, current),
                   "control_alone": ndcg10(vk, vy, control_pred),
                   "control_blend_0.1": ndcg10(
                       vk, vy, 0.9 * current + 0.1 * ranks(control_pred, vk.search_id)),
                   "segments": {}}
        predictions = {trees: np.empty(valid.sum(), dtype=np.float64)
                       for trees in (100, 150, 200)}
        valid_history = has_history[valid]
        for label, history_flag in (("cold", False), ("warm", True)):
            train_subset = train & (has_history == history_flag)
            valid_subset = valid_history == history_flag
            data = lgb.Dataset(
                x.loc[train_subset], label=(y[train_subset] > 0).astype("uint8"),
                weight=np.where(y[train_subset] == 3, 3.0, 1.0),
                categorical_feature=["category", "location_id"])
            model = lgb.train(params, data, num_boost_round=200)
            model.save_model(str(output / f"{label}_day{day}.txt"))
            for trees in predictions:
                predictions[trees][valid_subset] = model.predict(
                    x.loc[valid].iloc[np.flatnonzero(valid_subset)],
                    num_iteration=trees, num_threads=args.threads)
            results["segments"][label] = {
                "train_rows": int(train_subset.sum()),
                "validation_rows": int(valid_subset.sum()),
            }
            print(f"day {day}, {label}: {results['segments'][label]}", flush=True)
        results["specialists"] = {}
        for trees, pred in predictions.items():
            ranked = ranks(pred, vk.search_id)
            results["specialists"][str(trees)] = {
                "alone": ndcg10(vk, vy, pred),
                "blend_0.1": ndcg10(vk, vy, 0.9 * current + 0.1 * ranked),
                "blend_0.25": ndcg10(vk, vy, 0.75 * current + 0.25 * ranked),
            }
        outcome[str(day)] = results
        print(f"day {day}: {results}", flush=True)
    (output / "segment_models.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
