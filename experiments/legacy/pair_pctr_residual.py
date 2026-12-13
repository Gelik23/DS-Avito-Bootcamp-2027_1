"""Модуль ищет изменения pctr объявления между связанными показами."""
from __future__ import annotations

import numpy as np
import pandas as pd


BUYER_FIELDS = ["user_known", "user_views_7d", "user_logcat_views_7d",
                "user_logcat_median_view_price_7d", "category"]


def pair_signal(base: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    n = len(keys)
    frame = base[BUYER_FIELDS + ["item_age_days", "pctr",
                                  "user_logcat_hours_since_view"]].copy()
    frame["item_id"] = keys.item_id.to_numpy()
    frame["search_id"] = keys.search_id.to_numpy()
    frame["row"] = np.arange(n, dtype=np.int32)
    frame["key"] = pd.util.hash_pandas_object(
        frame[BUYER_FIELDS + ["item_id"]], index=False).to_numpy(dtype=np.uint64)
    frame = frame.sort_values(["key", "item_age_days"], kind="stable")
    group = frame.groupby("key", sort=False)
    next_pctr = group.pctr.shift(-1)
    next_age = group.item_age_days.shift(-1)
    next_clock = group.user_logcat_hours_since_view.shift(-1)
    next_search = group.search_id.shift(-1)
    seconds = (next_age - frame.item_age_days) * 86400
    clock_seconds = (next_clock - frame.user_logcat_hours_since_view) * 3600
    valid = (next_search.notna() & next_search.ne(frame.search_id)
             & seconds.between(1, 18000)
             & (clock_seconds - seconds).abs().lt(20).fillna(True))
    valid = valid.fillna(False)
    pairs = pd.DataFrame({
        "row": frame.loc[valid, "row"].to_numpy(),
        "search": frame.loc[valid, "search_id"].to_numpy(),
        "next_search": next_search.loc[valid].to_numpy(),
        "log_increase": np.log((next_pctr.loc[valid].to_numpy() + 0.0005)
                               / (frame.loc[valid, "pctr"].to_numpy() + 0.0005)),
    })
    if len(pairs) == 0:
        return pd.DataFrame({"raw": np.zeros(n, dtype=np.float32),
                             "residual": np.zeros(n, dtype=np.float32),
                             "overlap": np.zeros(n, dtype=np.float32)})
    pair_code = pd.factorize(pd.MultiIndex.from_frame(
        pairs[["search", "next_search"]]), sort=False)[0]
    pairs["median"] = pairs.groupby(pair_code, sort=False).log_increase.transform("median")
    pairs["overlap"] = pairs.groupby(pair_code, sort=False).log_increase.transform("size")
    raw = np.zeros(n, dtype=np.float32)
    residual = np.zeros(n, dtype=np.float32)
    overlap = np.zeros(n, dtype=np.float32)
    row = pairs.row.to_numpy()
    raw[row] = pairs.log_increase.to_numpy(dtype=np.float32)
    residual[row] = (pairs.log_increase - pairs["median"]).to_numpy(dtype=np.float32)
    overlap[row] = pairs.overlap.to_numpy(dtype=np.float32)
    return pd.DataFrame({"raw": raw, "residual": residual, "overlap": overlap})
