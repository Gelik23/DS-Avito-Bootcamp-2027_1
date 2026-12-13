"""Скрипт обучает модель с историей pctr при плотности показов как в тесте."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pctr_context_density_model_validation import subset_context
from pctr_residual_experiment import ranks
from solution import load_features, ndcg10
from text_extra import build_text_features


def fold_context(keys: pd.DataFrame, base: pd.DataFrame,
                 query_hash: np.ndarray, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_pickle(cache)
    fold = (pd.util.hash_pandas_object(keys.search_id, index=False)
            .to_numpy(dtype=np.uint64) % np.uint64(3)).astype(np.uint8)
    result = pd.DataFrame(index=keys.index,
                          columns=["pctr_peer_mean", "pctr_peer_count",
                                   "pctr_peer_minus_raw", "pctr_peer_rank_delta"],
                          dtype=np.float32)
    for day in sorted(keys.day.unique()):
        for part in range(3):
            mask = keys.day.eq(day).to_numpy() & (fold == part)
            context = subset_context(keys.loc[mask], base.loc[mask], query_hash[mask])
            result.loc[mask] = context.to_numpy(dtype=np.float32)
            print(f"day {day}, fold {part}: {mask.sum():,} rows, "
                  f"{context.pctr_peer_count.gt(1).mean():.1%} peer coverage", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    result.to_pickle(cache)
    return result


def main() -> None:
    source = Path("/Users/angelinatitova/Downloads/train.csv.gz")
    out = Path("outputs/pctr_context")
    base, keys, y = load_features(source, Path("outputs/train_features.pkl"))
    assert y is not None
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    extra = build_text_features(source, Path("outputs/extra_text_train.pkl"))
    hash_values = np.load(out / "train_query_hash.npy")
    context = fold_context(keys, base, hash_values, out / "train_fold3.pkl")
    extended = pd.concat([base, extra, context], axis=1)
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
        direct = incumbent + 6 * context.loc[valid, "pctr_peer_rank_delta"].to_numpy()
        dataset = lgb.Dataset(extended.loc[train], label=(y[train] > 0).astype("uint8"),
                              weight=np.where(y[train] == 3, 3.0, 1.0),
                              categorical_feature=["category", "location_id"])
        model = lgb.train(params, dataset, num_boost_round=220)
        model.save_model(str(out / f"context_fold_model_day{day}.txt"))
        pred = model.predict(extended.loc[valid], num_threads=8)
        model_rank = ranks(pred, vk.search_id)
        results[str(day)] = {
            "baseline": ndcg10(vk, vy, incumbent),
            "direct": ndcg10(vk, vy, direct),
            "model": ndcg10(vk, vy, pred),
            "blend_25": ndcg10(vk, vy, 0.75 * direct + 0.25 * model_rank),
            "blend_50": ndcg10(vk, vy, 0.50 * direct + 0.50 * model_rank),
            "blend_75": ndcg10(vk, vy, 0.25 * direct + 0.75 * model_rank),
        }
        print(day, results[str(day)], flush=True)
        (out / "fold_model_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
