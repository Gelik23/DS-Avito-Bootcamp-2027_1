"""Скрипт проверяет пользу совпадения редких слов для NDCG."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from intra_search_validation import rank
from solution import load_features, ndcg10


def main() -> None:
    _, keys, y = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                               Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/rare_query_match_train.pkl")
    latest = pd.read_pickle("outputs/pctr_context/train_fold3_latest.pkl")
    result = {}
    for day in (3, 4):
        mask = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[mask], y[mask]
        old = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        current = old + 4.0 * latest.loc[mask, "latest_delta"].to_numpy()
        row = {"current": ndcg10(vk, vy, current)}
        for column in extra.columns:
            value = rank(extra.loc[mask, column].to_numpy(), vk.search_id)
            for weight in (0.03, 0.06, 0.1):
                row[f"{column}_{weight}"] = ndcg10(vk, vy, current + weight * value)
        result[str(day)] = row
        print(day, row, flush=True)
    Path("outputs/rare_query_match_validation.json").write_text(json.dumps(result, indent=2),
                                                                    encoding="utf-8")


if __name__ == "__main__":
    main()
