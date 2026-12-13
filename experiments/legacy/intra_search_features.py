"""Модуль считает признаки сравнения объявлений внутри выдачи."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_intra_search(base: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    ids = keys.search_id.to_numpy()
    out = pd.DataFrame(index=base.index)
    g = base.groupby(ids, sort=False)
    log_price = np.log1p(base.price.clip(lower=0))
    log_age = np.log1p(base.item_age_days.clip(lower=0))
    values = {
        "pctr": base.pctr,
        "log_price": log_price,
        "log_age": log_age,
        "title_len": base.title_len,
        "user_item_views_7d": base.user_item_views_7d,
        "user_logcat_views_7d": base.user_logcat_views_7d,
        "price_personal_distance": base.price_vs_user_logcat_median_7d.abs(),
    }
    for name, value in values.items():
        group = value.groupby(ids, sort=False)
        mean = group.transform("mean")
        std = group.transform("std").fillna(0)
        out[name + "_z_search"] = ((value - mean) / (std + 1e-4)).astype("float32")
        out[name + "_center_search"] = (value - group.transform("median")).astype("float32")
        if name in ("pctr", "title_len", "user_item_views_7d", "price_personal_distance"):
            out[name + "_rank_search"] = group.rank(pct=True).astype("float32")
    pctr = base.pctr.clip(lower=0)
    pctr_group = pctr.groupby(ids, sort=False)
    out["pctr_fraction_search"] = (pctr / (pctr_group.transform("mean") + 1e-4)).astype("float32")
    out["pctr_share_search"] = (pctr / (pctr_group.transform("sum") + 1e-4)).astype("float32")
    out["pctr_max_gap_search"] = (pctr - pctr_group.transform("max")).astype("float32")
    out["pctr_desc_position"] = pctr_group.rank(ascending=False, method="min").astype("float32")
    winner_price = pd.Series(log_price.to_numpy(), index=base.index).where(
        pctr.eq(pctr_group.transform("max"))).groupby(ids, sort=False).transform("first")
    out["log_price_vs_pctr_winner"] = (log_price - winner_price).astype("float32")
    out["item_age_fraction"] = np.mod(base.item_age_days.to_numpy(), 1).astype("float32")
    return out
