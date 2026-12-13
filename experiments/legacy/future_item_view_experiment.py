"""Скрипт ищет признаки прежнего открытия объявления в поздних показах."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from solution import load_features, ndcg10


def future_view_matches(frame: pd.DataFrame, observed: pd.DataFrame,
                        tolerance: float) -> tuple[np.ndarray, dict]:
    earlier = pd.DataFrame({
        "item_id": frame.item_id.to_numpy(),
        "age": frame.item_age_days.to_numpy(),
        "row": np.arange(len(frame), dtype=np.int32),
    }).dropna(subset=["age"]).sort_values("age")
    later = pd.DataFrame({
        "item_id": observed.item_id.to_numpy(),
        "anchor": (observed.item_age_days -
                   observed.user_item_hours_since_view / 24).to_numpy(),
        "later_age": observed.item_age_days.to_numpy(),
    }).dropna(subset=["anchor", "later_age"]).sort_values("anchor")
    matched = pd.merge_asof(later, earlier, left_on="anchor", right_on="age",
                            by="item_id", direction="nearest", tolerance=tolerance)
    valid = matched.row.notna() & (matched.later_age > matched.age + 1e-5)
    row_index = matched.loc[valid, "row"].to_numpy(dtype=np.int64)
    flag = np.zeros(len(frame), dtype=np.uint8)
    flag[row_index] = 1
    return flag, {"later_view_rows": len(later), "matched_views": int(valid.sum()),
                  "flagged_rows": int(flag.sum())}


def main() -> None:
    source = Path("/Users/angelinatitova/Downloads/train.csv.gz")
    base, keys, y = load_features(source, Path("outputs/train_features.pkl"))
    assert y is not None
    frame = pd.concat([keys[["search_id", "item_id", "day"]],
                       base[["item_age_days", "user_item_hours_since_view"]]], axis=1)
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        incumbent = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        observed = frame.loc[valid]
        day_result = {"baseline": ndcg10(vk, vy, incumbent)}
        for tolerance in (0.001, 0.005, 0.01, 0.05):
            flag, counts = future_view_matches(observed, observed, tolerance)
            positives = int(np.sum(vy[flag > 0] > 0))
            trial = {**counts, "positives": positives,
                     "precision": positives / max(int(flag.sum()), 1)}
            for weight in (0.25, 0.5, 1.0, 2.0):
                trial[f"score_{weight}"] = ndcg10(vk, vy, incumbent + weight * flag)
            day_result[str(tolerance)] = trial
        results[str(day)] = day_result
        print(day, day_result, flush=True)
        Path("outputs/pctr_context/future_view_metrics.json").write_text(
            json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
