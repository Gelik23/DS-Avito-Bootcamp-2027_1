"""Скрипт проверяет, помогают ли прошлые открытия объявления."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from solution import load_features, ndcg10


def run(day: int, model_dir: Path, base: pd.DataFrame, extra: pd.DataFrame,
        keys: pd.DataFrame, target: np.ndarray) -> None:
    earlier = keys.day.lt(day).to_numpy()
    valid = keys.day.eq(day).to_numpy()
    valid_keys = keys.loc[valid]
    valid_y = target[valid]
    valid_base = base.loc[valid]
    valid_text = pd.concat([valid_base, extra.loc[valid]], axis=1)
    group = valid_keys.search_id.to_numpy()

    predictions = []
    for model_name, data in (("model_valid.txt", valid_text),
                             ("unweighted_valid.txt", valid_text),
                             ("ranker_valid.txt", valid_base)):
        prediction = lgb.Booster(model_file=str(model_dir / model_name)).predict(data, num_threads=8)
        predictions.append(pd.Series(prediction).groupby(group).rank(pct=True).to_numpy())
    baseline = 0.375 * (predictions[0] + predictions[1]) + 0.25 * predictions[2]

    past = pd.DataFrame({"item_id": keys.loc[earlier, "item_id"],
                         "clicked": (target[earlier] > 0).astype("int8")})
    history = past.groupby("item_id", sort=False).clicked.sum()
    past_clicks = valid_keys.item_id.map(history).fillna(0).to_numpy()
    signal = np.log1p(past_clicks)
    print(f"day {day}: baseline {ndcg10(valid_keys, valid_y, baseline):.8f}")
    print(f"day {day}: past clicked rows {(past_clicks > 0).sum()} / {len(past_clicks)}")
    for bonus in (0.02, 0.05, 0.1, 0.2):
        score = baseline + bonus * signal
        print(f"day {day}: bonus {bonus:.2f} -> {ndcg10(valid_keys, valid_y, score):.8f}")


def main() -> None:
    base, keys, target = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                       Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    run(3, Path("outputs_v3_day3"), base, extra, keys, target)
    run(4, Path("outputs_v3"), base, extra, keys, target)


if __name__ == "__main__":
    main()
