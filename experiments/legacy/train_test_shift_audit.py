"""Скрипт сравнивает состав обучающей и тестовой выборок."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from solution import load_features


def summarize(frame: pd.DataFrame, keys: pd.DataFrame,
              y: np.ndarray | None) -> list[dict]:
    out = []
    for day in sorted(keys.day.unique()):
        mask = keys.day.eq(day).to_numpy()
        rows = frame.loc[mask]
        sk = keys.loc[mask]
        size = sk.groupby("search_id", sort=False).size()
        pctr = rows.pctr.to_numpy()
        result = {
            "day": int(day), "rows": int(mask.sum()), "searches": len(size),
            "search_size_mean": float(size.mean()),
            "search_size_median": float(size.median()),
            "pctr_mean": float(np.mean(pctr)),
            "pctr_median": float(np.median(pctr)),
            "pctr_p90": float(np.quantile(pctr, 0.9)),
            "user_known_fraction": float(rows.user_known.mean()),
            "user_item_view_fraction": float((rows.user_item_views_7d > 0).mean()),
            "price_median": float(rows.price.median()),
            "age_median": float(rows.item_age_days.median()),
        }
        if y is not None:
            yy = y[mask]
            result["click_row_rate"] = float(np.mean(yy > 0))
            result["contact_row_rate"] = float(np.mean(yy == 3))
            result["active_search_fraction"] = float(pd.Series(yy > 0).groupby(
                sk.search_id.to_numpy()).max().mean())
        out.append(result)
    return out


def main() -> None:
    train, tk, y = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                 Path("outputs/train_features.pkl"))
    test, vk, _ = load_features(Path("/Users/angelinatitova/Downloads/test.csv.gz"),
                                Path("outputs/test_features.pkl"))
    report = {"train": summarize(train, tk, y), "test": summarize(test, vk, None)}
    Path("outputs/train_test_shift_audit.json").write_text(json.dumps(report, indent=2),
                                                             encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
