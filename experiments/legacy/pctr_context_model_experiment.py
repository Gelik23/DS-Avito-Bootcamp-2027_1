"""Скрипт обучает модель на признаках истории pctr."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from buyer_feature_engineering import incumbent_with_bonuses
from pctr_context import build_pctr_context
from pctr_residual_experiment import ranks
from solution import load_features, ndcg10
from text_extra import build_text_features
from text_matching import build_bigram_coverage


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pctr_context"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    source = args.data_dir / "train.csv.gz"
    base, keys, y = load_features(source, Path("outputs/train_features.pkl"))
    assert y is not None
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    extra = build_text_features(source, Path("outputs/extra_text_train.pkl"))
    context = build_pctr_context(source, base, keys, out / "train.pkl")
    bigram = pd.DataFrame({"query_bigram_coverage": build_bigram_coverage(
        source, Path("outputs/title_history/train_bigram.npy"))})
    x = pd.concat([base, extra], axis=1)
    extended = pd.concat([x, context], axis=1)
    params = {
        "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.045,
        "num_leaves": 31, "min_data_in_leaf": 300, "feature_fraction": 0.85,
        "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0,
        "verbosity": -1, "num_threads": args.threads, "seed": 42,
    }
    results = {}
    for day in (3, 4):
        train = keys.day.lt(day).to_numpy()
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        current = incumbent_with_bonuses(base, x, keys, y, valid, day, bigram, extra)
        direct = current + 6.0 * context.loc[valid, "pctr_peer_rank_delta"].to_numpy()
        np.save(out / f"incumbent_day{day}.npy", current)
        dataset = lgb.Dataset(extended.loc[train], label=(y[train] > 0).astype("uint8"),
                              weight=np.where(y[train] == 3, 3.0, 1.0),
                              categorical_feature=["category", "location_id"])
        model = lgb.train(params, dataset, num_boost_round=220)
        model.save_model(str(out / f"context_model_day{day}.txt"))
        day_result = {"baseline": ndcg10(vk, vy, current),
                      "direct": ndcg10(vk, vy, direct), "checkpoints": {}}
        for trees in (100, 150, 220):
            pred = model.predict(extended.loc[valid], num_iteration=trees,
                                 num_threads=args.threads)
            rank = ranks(pred, vk.search_id)
            trial = {"standalone": ndcg10(vk, vy, pred)}
            for weight in (0.1, 0.25, 0.5):
                trial[f"blend_direct_{weight}"] = ndcg10(
                    vk, vy, (1 - weight) * direct + weight * rank)
            day_result["checkpoints"][str(trees)] = trial
            print(f"day {day}, trees {trees}: {trial}", flush=True)
        results[str(day)] = day_result
        (out / "model_metrics.json").write_text(json.dumps(results, indent=2))
        importance = sorted(zip(extended.columns, model.feature_importance("gain")),
                            key=lambda pair: pair[1], reverse=True)
        print(f"day {day}, top features: {importance[:12]}", flush=True)


if __name__ == "__main__":
    main()
