"""Скрипт отделяет признаки покупателя от влияния цены и локации."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from buyer_feature_engineering import incumbent_with_bonuses
from pctr_residual_experiment import ranks
from solution import load_features
from text_bonus_validation import per_search_ndcg


def result(before: np.ndarray, after: np.ndarray) -> dict:
    delta = after - before
    return {"ndcg": float(after.mean()), "uplift": float(delta.mean()),
            "paired_se": float(delta.std(ddof=1) / np.sqrt(len(delta)))}


def price_rank_signal(price: np.ndarray, price_rank: np.ndarray,
                      median: np.ndarray, ids: pd.Series) -> np.ndarray:
    valid = np.isfinite(median) & np.isfinite(price) & np.isfinite(price_rank)
    below = (price < median) & valid
    median_rank = pd.Series(below.astype(np.float32)).groupby(
        ids.to_numpy(), sort=False).transform("mean").to_numpy()
    distance = np.abs(price_rank - median_rank)
    return ranks(np.where(valid, -distance, -1.0), ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    base, keys, y = load_features(args.data_dir / "train.csv.gz",
                                  Path("outputs/train_features.pkl"))
    raw_query = pd.read_csv(args.data_dir / "train.csv.gz", usecols=["query"],
                            dtype="string")["query"].fillna("")
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    matching = pd.read_pickle("outputs/text_matching/train_features.pkl")
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra], axis=1)
    outcome = {}
    rng = np.random.default_rng(42)
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        vb = base.loc[valid]
        current = incumbent_with_bonuses(base, x, keys, y, valid, day, matching, extra)
        before = per_search_ndcg(vk, vy, current)
        sid = vk.search_id
        price = vb.price.to_numpy(dtype=np.float32)
        price_rank = vb.price_rank_pct.to_numpy(dtype=np.float32)
        group_table = pd.DataFrame({
            "sid": sid.to_numpy(), "category": vb.category.astype(str).to_numpy(),
            "query": raw_query.loc[valid].to_numpy(),
            "median": vb.user_logcat_median_view_price_7d.to_numpy(dtype=np.float32),
            "search_price_median": vb.price_group_median.to_numpy(dtype=np.float32),
        }).drop_duplicates("sid")
        median_nunique = vb.user_logcat_median_view_price_7d.groupby(sid).nunique(dropna=False)
        group_table["uniform_median"] = group_table.sid.map(median_nunique).eq(1).to_numpy()
        group_table["price_bucket"] = pd.qcut(
            np.log1p(group_table.search_price_median.clip(lower=0)),
            q=10, labels=False, duplicates="drop").fillna(-1).astype(int)
        row_group = pd.Index(group_table.sid).get_indexer(sid)
        median = np.where(group_table.uniform_median.to_numpy(),
                          group_table["median"].to_numpy(), np.nan)
        actual = price_rank_signal(price, price_rank, median[row_group], sid)
        day_out = {"baseline": float(before.mean()),
                   "buyer_median": result(before, per_search_ndcg(vk, vy, current + 0.1 * actual)),
                   "shuffled_buyer_median": [],
                   "shuffled_same_query": []}
        for _ in range(3):
            permuted = median.copy()
            for _, indexes in group_table.groupby(["category", "price_bucket"], sort=False).indices.items():
                known = indexes[np.isfinite(median[indexes])]
                permuted[known] = median[rng.permutation(known)]
            shuffled_signal = price_rank_signal(price, price_rank, permuted[row_group], sid)
            day_out["shuffled_buyer_median"].append(
                result(before, per_search_ndcg(vk, vy, current + 0.1 * shuffled_signal)))
        same_query_groups = group_table.groupby(["category", "query"], sort=False).indices
        day_out["same_query_permutable_searches"] = int(sum(
            len(indexes[np.isfinite(median[indexes])])
            for indexes in same_query_groups.values()
            if len(indexes[np.isfinite(median[indexes])]) >= 2))
        for _ in range(3):
            permuted = median.copy()
            for indexes in same_query_groups.values():
                known = indexes[np.isfinite(median[indexes])]
                permuted[known] = median[rng.permutation(known)]
            shuffled_signal = price_rank_signal(price, price_rank, permuted[row_group], sid)
            day_out["shuffled_same_query"].append(
                result(before, per_search_ndcg(vk, vy, current + 0.1 * shuffled_signal)))
        locations = pd.DataFrame({"sid": sid.to_numpy(),
                                  "loc": vb.location_id.astype(str).to_numpy()})
        location_count = locations.groupby(["sid", "loc"], sort=False)["loc"].transform("size").to_numpy()
        location_rank = ranks(location_count, sid)
        day_out["location_frequency"] = {
            str(w): result(before, per_search_ndcg(vk, vy, current + w * location_rank))
            for w in (0.025, 0.05, 0.1)
        }
        repeat = np.log1p(vb.user_item_views_7d.fillna(0).clip(lower=0).to_numpy())
        relevant = pd.Series((vb.query_coverage.to_numpy() >= 0.5).astype(np.int8)).groupby(
            sid.to_numpy(), sort=False).transform("sum").to_numpy()
        search_size = vb.search_size.to_numpy()
        gates = {
            "relevant_count": np.clip(10 / (relevant + 1), 0.25, 2.0),
            "search_size": np.clip(35 / np.maximum(search_size, 1), 0.25, 2.0),
        }
        day_out["repeat_item_scarcity"] = {}
        for name, gate in gates.items():
            score = current + 0.1 * repeat * (gate - 1)
            day_out["repeat_item_scarcity"][name] = result(
                before, per_search_ndcg(vk, vy, score))
        outcome[str(day)] = day_out
        print(f"day {day}: {day_out}", flush=True)
    output = Path("outputs/buyer_features/context_ablation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(outcome, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
