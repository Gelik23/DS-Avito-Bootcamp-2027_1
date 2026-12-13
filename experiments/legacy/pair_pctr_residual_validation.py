"""Скрипт проверяет относительное изменение pctr на уменьшенной выборке."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from buyer_graph_future import future_pctr_delta
from pair_pctr_residual import pair_signal
from solution import load_features, ndcg10


def main() -> None:
    base, keys, y = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                  Path("outputs/train_features.pkl"))
    latest = pd.read_pickle("outputs/pctr_context/train_fold3_latest.pkl")
    folds = (pd.util.hash_pandas_object(keys.search_id, index=False)
             .to_numpy(dtype=np.uint64) % np.uint64(3)).astype(np.uint8)
    results = {}
    for day in (3, 4):
        day_mask = keys.day.eq(day).to_numpy()
        incumbent = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        row_day = np.flatnonzero(day_mask)
        day_results = []
        for fold in range(3):
            within_day = folds[row_day] == fold
            selected = row_day[within_day]
            vk, vy = keys.iloc[selected], y[selected]
            signal = pair_signal(base.iloc[selected], vk)
            baseline = incumbent[within_day] + 4.0 * latest.iloc[selected].latest_delta.to_numpy()
            future = future_pctr_delta(base.iloc[selected], vk)
            baseline += 20.0 * future
            raw = signal.raw.to_numpy()
            residual = signal.residual.to_numpy()
            overlap = signal.overlap.to_numpy()
            boost = np.where(overlap >= 3, residual, raw)
            boost = np.clip(boost, 0, 1)
            row = {"fold": fold, "rows": len(selected), "pairs": int(np.count_nonzero(overlap)),
                   "multi_item_pairs": int(np.count_nonzero(overlap >= 3)),
                   "baseline": ndcg10(vk, vy, baseline)}
            for weight in (0.05, 0.1, 0.2, 0.4):
                row[str(weight)] = ndcg10(vk, vy, baseline + weight * boost)
            day_results.append(row)
            print(day, row, flush=True)
        results[str(day)] = day_results
    Path("outputs/pair_pctr_residual_validation.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
