"""Скрипт проверяет признаки похожих объявлений в смеси с ансамблем."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from intra_search_validation import rank
from solution import load_features, ndcg10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-day", action="store_true")
    args = parser.parse_args()
    suffix = "_no_day" if args.no_day else ""
    base, keys, y = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    context = pd.read_pickle("outputs/pctr_context/train_fold3.pkl")
    latest = pd.read_pickle("outputs/pctr_context/train_fold3_latest.pkl")
    rare = pd.read_pickle("outputs/rare_query_match_train.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra, context], axis=1)
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        old = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        delta = latest.loc[valid, "latest_delta"].to_numpy()
        model = lgb.Booster(model_file=f"outputs/pctr_context/context_fold_model_day{day}.txt")
        cr = rank(model.predict(x.loc[valid], num_threads=8), vk.search_id)
        current = 0.75 * (old + 4.0 * delta) + 0.25 * cr
        rare_rank = rank(rare.loc[valid, "rare_exact_query_match"].to_numpy(), vk.search_id)
        row = {"current": ndcg10(vk, vy, current),
               "rare_only": ndcg10(vk, vy, current + 0.03 * rare_rank)}
        for iteration in (180, 250):
            pred = np.load(f"outputs/similar_candidate_pred_day{day}_{iteration}{suffix}.npy")
            peer_rank = rank(pred, vk.search_id)
            for weight in (0.1, 0.2, 0.3):
                row[f"peer_{iteration}_{weight}"] = ndcg10(
                    vk, vy, current + weight * peer_rank)
                row[f"peer_rare_{iteration}_{weight}"] = ndcg10(
                    vk, vy, current + weight * peer_rank + 0.03 * rare_rank)
        results[str(day)] = row
        print(day, row, flush=True)
    Path(f"outputs/similar_candidate_incremental{suffix}.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
