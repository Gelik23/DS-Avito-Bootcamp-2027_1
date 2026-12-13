"""Скрипт ищет слабые места модели по категориям и размеру выдачи."""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from solution import load_features, ndcg10


def run(day: int, base: pd.DataFrame, extra: pd.DataFrame,
        keys: pd.DataFrame, target: np.ndarray) -> pd.DataFrame:
    model_dir = Path("outputs_v3_day3" if day == 3 else "outputs_v3")
    valid = keys.day.eq(day).to_numpy()
    valid_base = base.loc[valid]
    valid_x = pd.concat([valid_base, extra.loc[valid]], axis=1)
    valid_keys = keys.loc[valid]
    valid_y = target[valid]
    group = valid_keys.search_id.to_numpy()

    def percentile(score: np.ndarray) -> np.ndarray:
        return pd.Series(score).groupby(group).rank(pct=True).to_numpy()

    weighted = lgb.Booster(model_file=str(model_dir / "model_valid.txt"))
    unweighted = lgb.Booster(model_file=str(model_dir / "unweighted_valid.txt"))
    ranker = lgb.Booster(model_file=str(model_dir / "ranker_valid.txt"))
    regressor = lgb.Booster(model_file=f"outputs/gain_regression_day{day}.txt")
    score = (0.375 * (percentile(weighted.predict(valid_x, num_threads=8)) +
                      percentile(unweighted.predict(valid_x, num_threads=8))) +
             0.25 * percentile(ranker.predict(valid_base, num_threads=8)))
    gain = 0.75 * score + 0.25 * percentile(regressor.predict(valid_x, num_threads=8))
    pctr = valid_base.pctr.to_numpy()
    category = valid_base.category.astype("int32").to_numpy()
    search_size = valid_base.search_size.to_numpy()
    size_bin = np.select((search_size <= 10, search_size <= 20, search_size <= 40),
                         ("1-10", "11-20", "21-40"), default="41+")
    rows = []
    for segment_name, segment in (("category", category), ("size", size_bin)):
        for value in np.unique(segment):
            take = segment == value
            segment_keys = valid_keys.loc[take]
            segment_y = valid_y[take]
            active = pd.Series(segment_y).groupby(segment_keys.search_id.to_numpy()).max().gt(0).sum()
            if active < 10:
                continue
            rows.append({"day": day, "segment": segment_name, "value": value,
                         "active_searches": int(active),
                         "pctr": ndcg10(segment_keys, segment_y, pctr[take]),
                         "three_way": ndcg10(segment_keys, segment_y, score[take]),
                         "with_regression": ndcg10(segment_keys, segment_y, gain[take])})
    return pd.DataFrame(rows)


def main() -> None:
    base, keys, target = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                       Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    results = pd.concat([run(day, base, extra, keys, target) for day in (3, 4)], ignore_index=True)
    results.to_csv("outputs/segment_diagnostics.csv", index=False)
    categories = results.query("segment == 'category' and active_searches >= 100").copy()
    categories["model_minus_pctr"] = categories.three_way - categories.pctr
    categories["regression_gain"] = categories.with_regression - categories.three_way
    print("categories with smallest model advantage")
    print(categories.sort_values(["day", "model_minus_pctr"]).groupby("day").head(12).to_string(index=False), flush=True)
    print("search size")
    print(results.query("segment == 'size'").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
