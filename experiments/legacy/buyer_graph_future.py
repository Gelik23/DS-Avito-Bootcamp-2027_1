"""Модуль считает изменение pctr между показами, связанными с одним покупателем."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _one_day(frame: pd.DataFrame) -> np.ndarray:
    search_codes, _ = pd.factorize(frame.search_id, sort=False)
    n_searches = int(search_codes.max()) + 1
    anchor = np.rint((frame.item_age_days.to_numpy() * 24
                      - frame.user_logcat_hours_since_view.to_numpy()) / 0.01)
    valid = np.isfinite(anchor)
    links = pd.DataFrame({
        "item": frame.item_id.to_numpy()[valid],
        "anchor": anchor[valid].astype(np.int64),
        "search": search_codes[valid],
    })
    first = links.groupby(["item", "anchor"], sort=False).search.transform("first").to_numpy()
    parent = np.arange(n_searches, dtype=np.int32)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for left, right in zip(first, links.search.to_numpy()):
        a, b = find(int(left)), find(int(right))
        if a != b:
            parent[b] = a
    roots = np.array([find(i) for i in range(n_searches)], dtype=np.int32)
    ordered = pd.DataFrame({
        "buyer": roots[search_codes],
        "item": frame.item_id.to_numpy(),
        "age": frame.item_age_days.to_numpy(),
        "pctr": frame.pctr.to_numpy(),
        "row": np.arange(len(frame), dtype=np.int32),
    }).sort_values(["buyer", "item", "age"], kind="stable")
    following = ordered.groupby(["buyer", "item"], sort=False).pctr.shift(-1)
    values = (following - ordered.pctr).clip(lower=0).fillna(0).to_numpy(dtype=np.float32)
    result = np.empty(len(frame), dtype=np.float32)
    result[ordered.row.to_numpy()] = values
    return result


def future_pctr_delta(base: pd.DataFrame, keys: pd.DataFrame,
                      cache: Path | None = None) -> np.ndarray:
    if cache is not None and cache.exists():
        saved = np.load(cache)
        if len(saved) != len(base):
            raise ValueError(f"Stale buyer pCTR cache: {cache}")
        return saved
    if len(base) != len(keys):
        raise ValueError("Features and keys have different row counts")
    result = np.zeros(len(base), dtype=np.float32)
    for day in sorted(keys.day.dropna().unique()):
        selected = np.flatnonzero(keys.day.eq(day).to_numpy())
        frame = pd.DataFrame({
            "search_id": keys.search_id.to_numpy()[selected],
            "item_id": keys.item_id.to_numpy()[selected],
            "item_age_days": base.item_age_days.to_numpy()[selected],
            "pctr": base.pctr.to_numpy()[selected],
            "user_logcat_hours_since_view":
                base.user_logcat_hours_since_view.to_numpy()[selected],
        })
        result[selected] = _one_day(frame)
        print(f"buyer pCTR day {int(day)}: {len(selected):,} rows, "
              f"{np.count_nonzero(result[selected]):,} future increases", flush=True)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite buyer pCTR feature")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, result)
    return result
