"""Скрипт проверяет CatBoost, который учитывает выдачу целиком."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from buyer_feature_engineering import incumbent_with_bonuses
from pctr_residual_experiment import ranks
from solution import load_features, ndcg10
from text_extra import build_text_features
from text_matching import build_bigram_coverage


def run(day: int, x: pd.DataFrame, base: pd.DataFrame,
        extra: pd.DataFrame, matching: pd.DataFrame,
        keys: pd.DataFrame, y: np.ndarray, output: Path,
        iterations: int, threads: int) -> dict:
    train_days = keys.day.lt(day).to_numpy()
    active = pd.Series(y).groupby(keys.search_id, sort=False).transform("max").gt(0).to_numpy()
    train = np.flatnonzero(train_days & active)
    search_ids = keys.search_id.to_numpy()
    train = train[np.argsort(search_ids[train], kind="stable")]
    valid = keys.day.eq(day).to_numpy()
    valid_keys, valid_y = keys.loc[valid], y[valid]
    pool = Pool(x.iloc[train], label=y[train],
                group_id=search_ids[train].astype(str),
                cat_features=["category", "location_id"])
    model = CatBoostRanker(
        iterations=iterations, depth=6, learning_rate=0.05,
        l2_leaf_reg=10, loss_function="YetiRank:mode=NDCG;top=10",
        random_seed=42, thread_count=threads, verbose=50,
        allow_writing_files=False,
    )
    print(f"day {day}: fitting on {len(train):,} rows / {pd.unique(search_ids[train]).size:,} active searches", flush=True)
    model.fit(pool)
    model.save_model(str(output / f"catboost_listwise_day{day}.cbm"))
    current = incumbent_with_bonuses(base, pd.concat([base, extra], axis=1),
                                      keys, y, valid, day, matching, extra)
    current_metric = ndcg10(valid_keys, valid_y, current)
    result = {"day": day, "train_rows": len(train), "incumbent": current_metric,
              "checkpoints": {}}
    for trees in sorted(set([iterations // 2, iterations])):
        pred = model.predict(x.loc[valid], ntree_end=trees, thread_count=threads)
        pred_rank = ranks(pred, valid_keys.search_id)
        trial = {"standalone": ndcg10(valid_keys, valid_y, pred)}
        for weight in (0.1, 0.25, 0.5):
            trial[f"blend_{weight}"] = ndcg10(
                valid_keys, valid_y, (1 - weight) * current + weight * pred_rank)
        result["checkpoints"][str(trees)] = trial
        print(f"day {day}, trees {trees}: {trial}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/listwise"))
    parser.add_argument("--iterations", type=int, default=250)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--days", type=int, nargs="+", default=[4, 3])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base, keys, y = load_features(args.data_dir / "train.csv.gz", Path("outputs/train_features.pkl"))
    assert y is not None
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    extra = build_text_features(args.data_dir / "train.csv.gz", Path("outputs/extra_text_train.pkl"))
    matching = pd.DataFrame({"query_bigram_coverage": build_bigram_coverage(
        args.data_dir / "train.csv.gz", Path("outputs/listwise/train_bigram.npy"))})
    x = pd.concat([base, extra], axis=1)
    for col in ("category", "location_id"):
        x[col] = x[col].astype("int32").astype(str)
    metrics_path = args.output_dir / "metrics.json"
    results = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for day in args.days:
        results[str(day)] = run(day, x, base, extra, matching, keys, y,
                                args.output_dir, args.iterations, args.threads)
        metrics_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
