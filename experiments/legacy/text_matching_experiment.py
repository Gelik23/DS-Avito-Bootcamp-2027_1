"""Скрипт проверяет признаки совпадения запроса и заголовка."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pctr_residual_experiment import incumbent, ranks
from solution import load_features, ndcg10
from text_matching import build_features, fit_idf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", type=int, choices=[3, 4], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    train_source = args.data_dir / "train.csv.gz"
    output = Path("outputs/text_matching")
    output.mkdir(parents=True, exist_ok=True)
    word_idf, char_idf, unknown = fit_idf(train_source, output / "idf.pkl")
    match = build_features(train_source, output / "train_features.pkl",
                           word_idf, char_idf, unknown)
    base, keys, y = load_features(train_source, Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    if not (len(match) == len(base) == len(extra)):
        raise ValueError("Text feature rows do not match base rows")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    old_x = pd.concat([base, extra], axis=1)
    x = pd.concat([old_x, match], axis=1)
    train = keys.day.lt(args.day).to_numpy()
    valid = keys.day.eq(args.day).to_numpy()
    tx, vx = x.loc[train], x.loc[valid]
    ty, vy = y[train], y[valid]
    vk = keys.loc[valid]
    old_score = incumbent(base, old_x, keys, y, valid, args.day)
    results: dict = {"incumbent": ndcg10(vk, vy, old_score), "models": {}}
    print(f"day {args.day}: incumbent {results['incumbent']:.8f}", flush=True)
    params = {
        "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.045,
        "num_leaves": 31, "min_data_in_leaf": 300, "feature_fraction": 0.85,
        "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0,
        "verbosity": -1, "num_threads": args.threads, "seed": 42,
    }
    for name, contact_weight in (("unweighted", 1.0), ("contact_weighted", 3.0)):
        train_data = lgb.Dataset(tx, label=(ty > 0).astype("uint8"),
                                 weight=np.where(ty == 3, contact_weight, 1.0),
                                 categorical_feature=["category", "location_id"])
        valid_data = lgb.Dataset(vx, label=(vy > 0).astype("uint8"),
                                 weight=np.where(vy == 3, contact_weight, 1.0),
                                 reference=train_data,
                                 categorical_feature=["category", "location_id"])
        model = lgb.train(params, train_data, num_boost_round=350,
                          valid_sets=[valid_data],
                          callbacks=[lgb.early_stopping(60, verbose=False)])
        model.save_model(str(output / f"day{args.day}_{name}.txt"))
        trials = {}
        for iteration in sorted({60, 90, 120, 160, model.best_iteration}):
            if iteration > model.current_iteration():
                continue
            prediction = model.predict(vx, num_iteration=iteration, num_threads=args.threads)
            rank = ranks(prediction, vk.search_id)
            row = {"alone": ndcg10(vk, vy, prediction)}
            for weight in (0.1, 0.25, 0.4):
                row[f"incumbent_mix_{weight}"] = ndcg10(
                    vk, vy, (1 - weight) * old_score + weight * rank)
            trials[str(iteration)] = row
            print(f"day {args.day}, {name}, trees {iteration}: {row}", flush=True)
        importance = sorted(zip(model.feature_name(), model.feature_importance("gain")),
                            key=lambda pair: -pair[1])[:20]
        results["models"][name] = {"best_logloss_iteration": model.best_iteration,
                                    "trials": trials, "top_features": importance}
    (output / f"metrics_day{args.day}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
