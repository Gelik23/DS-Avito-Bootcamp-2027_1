"""Модуль связывает повторные показы по истории покупателя без меток."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_delta(raw: pd.DataFrame, mode: str = "global") -> pd.DataFrame:
    n = len(raw)
    raw = raw.copy()
    raw["row"] = np.arange(n, dtype=np.int32)
    search = raw.drop_duplicates("search_id").copy()
    fields = ["day", "user_known", "user_views_7d", "user_logcat_views_7d",
              "user_logcat_median_view_price_7d", "category"]
    if mode == "query":
        fields.append("query")
    elif mode == "adaptive":
        search["key_query"] = np.where(
            search.user_views_7d.ge(10) & search.user_logcat_views_7d.gt(0),
            "", search["query"].fillna(""))
        fields.append("key_query")
    elif mode != "global":
        raise ValueError(f"Unknown fingerprint mode: {mode}")
    search["fingerprint"] = pd.util.hash_pandas_object(
        search[fields], index=False).to_numpy(dtype=np.uint64)
    raw["fingerprint"] = raw.search_id.map(search.set_index("search_id").fingerprint)
    raw["relative"] = raw.pctr / (raw.pctr_group_median + 0.001)
    pairs = raw.sort_values(["fingerprint", "item_id", "item_age_days"],
                            kind="stable")
    group = pairs.groupby(["fingerprint", "item_id"], sort=False)
    next_age = group.item_age_days.shift(-1)
    next_pctr = group.pctr.shift(-1)
    next_relative = group.relative.shift(-1)
    next_clock = group.user_logcat_hours_since_view.shift(-1)
    next_search = group.search_id.shift(-1)
    dt = (next_age - pairs.item_age_days) * 86400
    clock_dt = (next_clock - pairs.user_logcat_hours_since_view) * 3600
    valid = dt.between(1, 18000) & next_search.ne(pairs.search_id)
    has_clock = clock_dt.notna()
    valid &= (~has_clock) | (dt - clock_dt).abs().lt(20)
    raw_jump = (next_pctr - pairs.pctr).where(valid).fillna(0).to_numpy(dtype=np.float32)
    rel_jump = (next_relative - pairs.relative).where(valid).fillna(0).to_numpy(dtype=np.float32)
    clock_valid = valid.to_numpy(dtype=np.int8)
    result = np.zeros((n, 3), dtype=np.float32)
    result[pairs.row.to_numpy(), 0] = raw_jump
    result[pairs.row.to_numpy(), 1] = rel_jump
    result[pairs.row.to_numpy(), 2] = clock_valid
    return pd.DataFrame(result, columns=["jump", "relative_jump", "has_next"])
