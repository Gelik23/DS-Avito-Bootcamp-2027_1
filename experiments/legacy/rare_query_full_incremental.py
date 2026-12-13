"""Скрипт проверяет совпадение редких слов после добавления истории pctr."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from intra_search_validation import rank
from solution import load_features, ndcg10


def main() -> None:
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
        row = {"current": ndcg10(vk, vy, current)}
        for column in ("rare_exact_query_match", "rare_prefix_query_match"):
            signal = rank(rare.loc[valid, column].to_numpy(), vk.search_id)
            for weight in (0.02, 0.03, 0.05):
                row[f"{column}_{weight}"] = ndcg10(vk, vy, current + weight * signal)
        results[str(day)] = row
        print(day, row, flush=True)
    Path("outputs/rare_query_full_incremental.json").write_text(json.dumps(results, indent=2),
                                                                   encoding="utf-8")


if __name__ == "__main__":
    main()
