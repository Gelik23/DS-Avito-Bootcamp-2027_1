"""Модуль собирает историю pctr для одинаковых запросов и локаций."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def query_hashes(source: Path, cache: Path) -> np.ndarray:
    if cache.exists():
        return np.load(cache)
    blocks = []
    for chunk in pd.read_csv(source, usecols=["query"], dtype="string", chunksize=200_000):
        query = chunk["query"].fillna("").str.lower().str.strip()
        blocks.append(pd.util.hash_pandas_object(query, index=False).to_numpy(dtype=np.uint64))
    result = np.concatenate(blocks)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, result)
    return result


def build_pctr_context(source: Path, base: pd.DataFrame, keys: pd.DataFrame,
                       cache: Path, group_by_day: bool = True) -> pd.DataFrame:
    if cache.exists():
        saved = pd.read_pickle(cache)
        if len(saved) != len(base):
            raise ValueError(f"Stale pCTR context cache: {cache}")
        return saved
    query_hash = query_hashes(source, cache.with_name(cache.stem + "_query_hash.npy"))
    if len(query_hash) != len(base):
        raise ValueError("Query rows do not match feature rows")
    n = len(base)
    mean = np.empty(n, dtype=np.float32)
    count = np.empty(n, dtype=np.float32)
    raw_pctr = base.pctr.to_numpy(dtype=np.float32)
    days = sorted(keys.day.dropna().unique()) if group_by_day else [None]
    for day in days:
        selected = (np.flatnonzero(keys.day.eq(day).to_numpy())
                    if day is not None else np.arange(n))
        day_keys = keys.iloc[selected]
        day_base = base.iloc[selected]
        ids = day_keys.search_id.to_numpy()
        starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        sizes = np.diff(np.r_[starts, len(ids)])
        group_table = pd.DataFrame({
            "query": query_hash[selected][starts],
            "location": day_base.location_id.astype("int32").to_numpy()[starts],
            "category": day_base.category.astype("int32").to_numpy()[starts],
        })
        group_id, _ = pd.factorize(pd.MultiIndex.from_frame(group_table), sort=False)
        row_group = np.repeat(group_id, sizes)
        frame = pd.DataFrame({"group": row_group,
                              "item": day_keys.item_id.to_numpy(),
                              "pctr": raw_pctr[selected]})
        grouped = frame.groupby(["group", "item"], sort=False).pctr
        mean[selected] = grouped.transform("mean").to_numpy(dtype=np.float32)
        count[selected] = grouped.transform("size").to_numpy(dtype=np.float32)
        period = f"day {int(day)}" if day is not None else "all days"
        print(f"pCTR context {period}: {len(selected):,} rows, "
              f"{np.mean(count[selected] > 1):.1%} repeated query/item rows", flush=True)
    ids = keys.search_id.to_numpy()
    mean_rank = pd.Series(mean).groupby(ids, sort=False).rank(pct=True).to_numpy(dtype=np.float32)
    raw_rank = pd.Series(raw_pctr).groupby(ids, sort=False).rank(pct=True).to_numpy(dtype=np.float32)
    result = pd.DataFrame({
        "pctr_peer_mean": mean,
        "pctr_peer_count": count,
        "pctr_peer_minus_raw": mean - raw_pctr,
        "pctr_peer_rank_delta": mean_rank - raw_rank,
    })
    cache.parent.mkdir(parents=True, exist_ok=True)
    result.to_pickle(cache)
    return result


def build_latest_pctr_delta(source: Path, base: pd.DataFrame,
                            keys: pd.DataFrame, cache: Path) -> pd.DataFrame:
    if cache.exists():
        saved = pd.read_pickle(cache)
        if len(saved) != len(base):
            raise ValueError(f"Stale latest-pCTR cache: {cache}")
        return saved
    query_hash = query_hashes(source, cache.with_name(cache.stem + "_query_hash.npy"))
    n = len(base)
    latest = np.empty(n, dtype=np.float32)
    maximum = np.empty(n, dtype=np.float32)
    item_latest = np.empty(n, dtype=np.float32)
    raw = base.pctr.to_numpy(dtype=np.float32)
    age = base.item_age_days.to_numpy(dtype=np.float32)
    for day in sorted(keys.day.dropna().unique()):
        selected = np.flatnonzero(keys.day.eq(day).to_numpy())
        day_keys = keys.iloc[selected]
        day_base = base.iloc[selected]
        ids = day_keys.search_id.to_numpy()
        starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        sizes = np.diff(np.r_[starts, len(ids)])
        group_table = pd.DataFrame({
            "query": query_hash[selected][starts],
            "location": day_base.location_id.astype("int32").to_numpy()[starts],
            "category": day_base.category.astype("int32").to_numpy()[starts],
        })
        group_id, _ = pd.factorize(pd.MultiIndex.from_frame(group_table), sort=False)
        frame = pd.DataFrame({
            "group": np.repeat(group_id, sizes),
            "item": day_keys.item_id.to_numpy(),
            "pctr": raw[selected],
            "age": age[selected],
        })
        pairs = pd.MultiIndex.from_frame(frame[["group", "item"]])
        maximum[selected] = frame.groupby(["group", "item"], sort=False).pctr.max().reindex(
            pairs).to_numpy(dtype=np.float32)
        chronological = frame.sort_values("age", kind="stable")
        latest[selected] = chronological.groupby(["group", "item"], sort=False).pctr.last().reindex(
            pairs).to_numpy(dtype=np.float32)
        item_latest[selected] = chronological.groupby("item", sort=False).pctr.last().reindex(
            frame["item"]).to_numpy(dtype=np.float32)
        print(f"latest pCTR day {int(day)}: {len(selected):,} rows", flush=True)
    ids = keys.search_id.to_numpy()
    raw_rank = pd.Series(raw).groupby(ids, sort=False).rank(pct=True).to_numpy(dtype=np.float32)
    latest_rank = pd.Series(latest).groupby(ids, sort=False).rank(pct=True).to_numpy(dtype=np.float32)
    max_rank = pd.Series(maximum).groupby(ids, sort=False).rank(pct=True).to_numpy(dtype=np.float32)
    item_rank = pd.Series(item_latest).groupby(ids, sort=False).rank(pct=True).to_numpy(dtype=np.float32)
    result = pd.DataFrame({
        "pctr_latest_rank_delta": latest_rank - raw_rank,
        "pctr_max_rank_delta": max_rank - raw_rank,
        "pctr_item_latest_rank_delta": item_rank - raw_rank,
    })
    cache.parent.mkdir(parents=True, exist_ok=True)
    result.to_pickle(cache)
    return result
