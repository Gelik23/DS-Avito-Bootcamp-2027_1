"""Скрипт проверяет, как порядок равных скоров влияет на метрику."""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from solution import load_features, ndcg10


def run(day: int, base: pd.DataFrame, extra: pd.DataFrame,
        keys: pd.DataFrame, target: np.ndarray) -> None:
    model_dir = Path("outputs_v3_day3" if day == 3 else "outputs_v3")
    valid = keys.day.eq(day).to_numpy()
    valid_base = base.loc[valid]
    valid_x = pd.concat([valid_base, extra.loc[valid]], axis=1)
    valid_keys = keys.loc[valid]
    valid_y = target[valid]
    group = valid_keys.search_id.to_numpy()

    def percentile(score: np.ndarray) -> np.ndarray:
        return pd.Series(score).groupby(group).rank(pct=True).to_numpy()

    raw = {}
    for name, file_name, features in (
        ("weighted", "model_valid.txt", valid_x),
        ("unweighted", "unweighted_valid.txt", valid_x),
        ("ranker", "ranker_valid.txt", valid_base),
    ):
        model = lgb.Booster(model_file=str(model_dir / file_name))
        raw[name] = model.predict(features, num_threads=8)
    model = lgb.Booster(model_file=f"outputs/gain_regression_day{day}.txt")
    raw["regression"] = model.predict(valid_x, num_threads=8)
    raw["pctr"] = valid_base.pctr.to_numpy()
    score = 0.375 * (percentile(raw["weighted"]) + percentile(raw["unweighted"])) + 0.25 * percentile(raw["ranker"])
    score_reg = 0.75 * score + 0.25 * percentile(raw["regression"])
    for title, current in (("three_way", score), ("with_regression", score_reg)):
        tied = pd.DataFrame({"search": group, "score": current}).duplicated(["search", "score"], keep=False).to_numpy()
        print(f"day {day} {title}: baseline {ndcg10(valid_keys, valid_y, current):.8f}; tied rows {tied.mean():.3%}", flush=True)
        for name in ("pctr", "weighted", "unweighted", "ranker", "regression"):
            perturbed = current + 1e-6 * raw[name]
            print(f"day {day} {title}: tie break {name} -> {ndcg10(valid_keys, valid_y, perturbed):.8f}", flush=True)


def main() -> None:
    base, keys, target = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                       Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    for day in (3, 4):
        run(day, base, extra, keys, target)


if __name__ == "__main__":
    main()
