"""Скрипт проверяет ранжировщик LightGBM на выдачах с действием."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pctr_residual_experiment import incumbent, ranks
from solution import load_features, ndcg10


def ordered_rows(keys: pd.DataFrame, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    selected = np.flatnonzero(mask)
    ids = keys.search_id.to_numpy()
    selected = selected[np.argsort(ids[selected], kind="stable")]
    groups = keys.iloc[selected].groupby("search_id", sort=False).size().to_numpy()
    return selected, groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", type=int, required=True, choices=[3, 4])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    day = args.day
    base, keys, y = load_features(args.data_dir / "train.csv.gz",
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    match = pd.read_pickle("outputs/text_matching/train_features.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra], axis=1)
    active = pd.Series(y).groupby(keys.search_id, sort=False).transform("max").gt(0).to_numpy()
    train_mask = keys.day.lt(day).to_numpy() & active
    valid_mask = keys.day.eq(day).to_numpy()
    train_order, train_groups = ordered_rows(keys, train_mask)
    valid_order, valid_groups = ordered_rows(keys, valid_mask & active)
    train_data = lgb.Dataset(x.iloc[train_order], label=y[train_order].astype("int8"),
                             group=train_groups, categorical_feature=["category", "location_id"])
    valid_data = lgb.Dataset(x.iloc[valid_order], label=y[valid_order].astype("int8"),
                             group=valid_groups, reference=train_data,
                             categorical_feature=["category", "location_id"])
    params = {
        "objective": "rank_xendcg", "metric": "ndcg", "eval_at": [10],
        "label_gain": [0, 1, 2, 3], "learning_rate": 0.045,
        "num_leaves": 31, "min_data_in_leaf": 150, "feature_fraction": 0.85,
        "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0,
        "verbosity": -1, "num_threads": 8, "seed": 42,
    }
    model = lgb.train(params, train_data, num_boost_round=350,
                      valid_sets=[valid_data],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
    model.save_model(f"outputs/xendcg_day{day}.txt")
    vk, vy = keys.loc[valid_mask], y[valid_mask]
    new = ranks(model.predict(x.loc[valid_mask], num_threads=8), vk.search_id)
    old_dir = Path("outputs_v3_day3" if day == 3 else "outputs_v3")
    old = ranks(lgb.Booster(model_file=str(old_dir / "ranker_valid.txt")).predict(
        base.loc[valid_mask], num_threads=8), vk.search_id)
    current = incumbent(base, x, keys, y, valid_mask, day)
    current += 0.05*ranks(match.loc[valid_mask, "query_bigram_coverage"].to_numpy(), vk.search_id)
    current += 0.1*np.log1p(base.loc[valid_mask, "user_item_views_7d"].fillna(0).clip(lower=0).to_numpy())
    metrics = {"day": day, "best_iteration": model.best_iteration,
               "current": ndcg10(vk,vy,current), "xendcg_standalone": ndcg10(vk,vy,new)}
    for weight in (0.5, 1.0, 2.0):
        metrics[f"replace_ranker_{weight}"] = ndcg10(vk,vy,current+0.09375*weight*(new-old))
    for weight in (0.05, 0.1, 0.2):
        metrics[f"add_ranker_{weight}"] = ndcg10(vk,vy,current+weight*new)
    print(metrics,flush=True)
    Path(f"outputs/xendcg_metrics_day{day}.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
