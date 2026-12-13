"""Скрипт проверяет добавление групповой softmax-модели к ансамблю."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from group_softmax_experiment import percentile
from solution import load_features, ndcg10


def main() -> None:
    base, keys, y = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    context = pd.read_pickle("outputs/pctr_context/train_fold3.pkl")
    latest = pd.read_pickle("outputs/pctr_context/train_fold3_latest.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra], axis=1)
    extended = pd.concat([x, context], axis=1)
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        old = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        delta = latest.loc[valid, "latest_delta"].to_numpy()
        context_model = lgb.Booster(model_file=f"outputs/pctr_context/context_fold_model_day{day}.txt")
        context_rank = percentile(context_model.predict(extended.loc[valid], num_threads=8),
                                  vk.search_id)
        softmax_model = lgb.Booster(model_file=f"outputs/group_softmax_day{day}.txt")
        softmax_rank = percentile(softmax_model.predict(x.loc[valid], num_threads=8),
                                  vk.search_id)
        current = 0.75 * (old + 4.0 * delta) + 0.25 * context_rank
        row = {"current": ndcg10(vk, vy, current)}
        for weight in (0.1, 0.2, 0.3, 0.4):
            row[str(weight)] = ndcg10(vk, vy, current + weight * softmax_rank)
        results[str(day)] = row
        print(day, row, flush=True)
    Path("outputs/group_softmax_incremental.json").write_text(json.dumps(results, indent=2),
                                                                  encoding="utf-8")


if __name__ == "__main__":
    main()
