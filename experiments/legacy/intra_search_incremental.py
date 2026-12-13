"""Скрипт проверяет модель с признаками внутри выдачи в смеси с ансамблем."""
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
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra, context], axis=1)
    result = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        old = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        delta = latest.loc[valid, "latest_delta"].to_numpy()
        model = lgb.Booster(model_file=f"outputs/pctr_context/context_fold_model_day{day}.txt")
        context_rank = rank(model.predict(x.loc[valid], num_threads=8), vk.search_id)
        current = 0.75 * (old + 4.0 * delta) + 0.25 * context_rank
        row = {"current": ndcg10(vk, vy, current)}
        for iteration in (120, 180, 250):
            pred = np.load(f"outputs/intra_search_pred_day{day}_{iteration}.npy")
            r = rank(pred, vk.search_id)
            for weight in (0.05, 0.1, 0.2, 0.3):
                row[f"{iteration}_{weight}"] = ndcg10(vk, vy, current + weight * r)
        result[str(day)] = row
        print(day, row, flush=True)
    Path("outputs/intra_search_incremental.json").write_text(json.dumps(result, indent=2),
                                                                encoding="utf-8")


if __name__ == "__main__":
    main()
