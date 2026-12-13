"""Модуль считает историю объявления только по предыдущим дням."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


COLUMNS = ("hist_impressions", "hist_clicks", "hist_contacts", "hist_expected_clicks")


def build_item_history(keys: pd.DataFrame, target: np.ndarray,
                       pctr: pd.Series, cache: Path | None = None) -> pd.DataFrame:
    if cache is not None and cache.exists():
        cached = pd.read_pickle(cache)
        if len(cached) == len(keys):
            return cached
    result = np.zeros((len(keys), len(COLUMNS)), dtype=np.float32)
    accumulated = None
    for day in sorted(keys.day.unique()):
        mask = keys.day.eq(day).to_numpy()
        current_items = keys.loc[mask, "item_id"]
        if accumulated is not None:
            prior = accumulated.reindex(current_items).fillna(0)
            result[mask] = prior.to_numpy(dtype=np.float32)
        daily = pd.DataFrame({
            "item_id": current_items.to_numpy(),
            COLUMNS[0]: np.ones(mask.sum(), dtype=np.float32),
            COLUMNS[1]: (target[mask] > 0).astype(np.float32),
            COLUMNS[2]: (target[mask] == 3).astype(np.float32),
            COLUMNS[3]: pctr.loc[mask].to_numpy(dtype=np.float32),
        }).groupby("item_id", sort=False).sum()
        accumulated = daily if accumulated is None else accumulated.add(daily, fill_value=0)
        print(f"item history through day {day}: {len(accumulated):,} items", flush=True)
    output = pd.DataFrame(result, columns=COLUMNS, index=keys.index)
    output["hist_click_rate"] = np.where(result[:, 0] > 0,
                                          (result[:, 1]+0.1)/(result[:, 0]+2), 0).astype(np.float32)
    output["hist_click_residual"] = (result[:, 1]-result[:, 3]).astype(np.float32)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        output.to_pickle(cache)
    return output
