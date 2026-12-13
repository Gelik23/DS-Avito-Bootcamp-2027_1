"""Скрипт проверяет признаки интереса покупателя по доступным полям."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pctr_residual_experiment import incumbent, ranks
from solution import load_features, ndcg10
from text_bonus_validation import per_search_ndcg

FEATURES = (
    "buyer_price_gap_abs", "buyer_price_gap_below", "buyer_price_gap_above",
    "buyer_price_fit", "buyer_price_rank_distance", "buyer_category_focus",
    "buyer_category_recency_log", "buyer_item_recency_log",
    "buyer_interest_strength", "buyer_price_fit_strength",
)


def build_features(base: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    gap = base["price_vs_user_logcat_median_7d"].to_numpy(dtype=np.float32)
    views = base["user_views_7d"].fillna(0).to_numpy(dtype=np.float32)
    category_views = base["user_logcat_views_7d"].fillna(0).to_numpy(dtype=np.float32)
    share = base["user_logcat_view_share_7d"].fillna(0).clip(0, 1).to_numpy(dtype=np.float32)
    recency = base["user_logcat_hours_since_view"].to_numpy(dtype=np.float32)
    item_recency = base["user_item_hours_since_view"].to_numpy(dtype=np.float32)
    median = base["user_logcat_median_view_price_7d"].to_numpy(dtype=np.float32)
    price = base["price"].to_numpy(dtype=np.float32)
    has_price = np.isfinite(gap)
    abs_gap = np.abs(gap)
    focus = category_views / np.maximum(views, 1)
    recency_factor = np.exp(-np.nan_to_num(recency, nan=999.0) / 72.0)
    strength = np.log1p(category_views) * focus * recency_factor
    group, _ = pd.factorize(keys.search_id, sort=False)
    prices = np.where(np.isfinite(price), price, np.inf)
    order = np.lexsort((prices, group))
    dtype = np.dtype([("group", np.int32), ("price", np.float32)])
    sorted_pairs = np.empty(len(price), dtype=dtype)
    sorted_pairs["group"] = group[order]
    sorted_pairs["price"] = prices[order]
    queried_pairs = np.empty(len(price), dtype=dtype)
    queried_pairs["group"] = group
    queried_pairs["price"] = np.where(np.isfinite(median), median, np.inf)
    sizes = np.bincount(group)
    starts = np.cumsum(sizes) - sizes
    valid_sizes = np.bincount(group, weights=np.isfinite(price))
    below_count = np.searchsorted(sorted_pairs, queried_pairs, side="left") - starts[group]
    median_rank = below_count / np.maximum(valid_sizes[group], 1)
    rank_distance = np.abs(base["price_rank_pct"].to_numpy(dtype=np.float32) - median_rank)
    result = pd.DataFrame({
        "buyer_price_gap_abs": np.where(has_price, abs_gap, np.nan),
        "buyer_price_gap_below": np.where(has_price, np.maximum(-gap, 0), np.nan),
        "buyer_price_gap_above": np.where(has_price, np.maximum(gap, 0), np.nan),
        "buyer_price_fit": np.where(has_price, np.exp(-abs_gap), np.nan),
        "buyer_price_rank_distance": np.where(np.isfinite(median), rank_distance, np.nan),
        "buyer_category_focus": focus,
        "buyer_category_recency_log": np.log1p(np.maximum(recency, 0)),
        "buyer_item_recency_log": np.log1p(np.maximum(item_recency, 0)),
        "buyer_interest_strength": strength,
        "buyer_price_fit_strength": np.where(has_price, np.exp(-abs_gap) * strength, np.nan),
    }, columns=FEATURES).astype(np.float32)
    return result


def incumbent_with_bonuses(base: pd.DataFrame, x: pd.DataFrame,
                           keys: pd.DataFrame, target: np.ndarray,
                           valid: np.ndarray, day: int,
                           bigram: pd.DataFrame, extra: pd.DataFrame) -> np.ndarray:
    ids = keys.loc[valid, "search_id"]
    score = incumbent(base, x, keys, target, valid, day)
    score += 0.05 * ranks(bigram.loc[valid, "query_bigram_coverage"].to_numpy(), ids)
    score += 0.1 * np.log1p(base.loc[valid, "user_item_views_7d"].fillna(0).clip(lower=0).to_numpy())
    score += 0.1 * ranks(extra.loc[valid, "stem_query_coverage"].to_numpy(), ids)
    return score


def direct_experiment(base: pd.DataFrame, keys: pd.DataFrame,
                      y: np.ndarray, extra: pd.DataFrame,
                      buyer: pd.DataFrame, matching: pd.DataFrame) -> dict:
    x = pd.concat([base, extra], axis=1)
    outcome = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        current = incumbent_with_bonuses(base, x, keys, y, valid, day, matching, extra)
        before = per_search_ndcg(vk, vy, current)
        candidate_price = base.loc[valid, "price"].fillna(0).clip(lower=0).to_numpy()
        category_views = base.loc[valid, "user_logcat_views_7d"].fillna(0).to_numpy()
        share = base.loc[valid, "user_logcat_view_share_7d"].fillna(0).clip(0, 1).to_numpy()
        hours = base.loc[valid, "user_logcat_hours_since_view"].fillna(999).to_numpy()
        confidence = (category_views / (category_views + 10)) * share * np.exp(-hours / 168)
        group_median = base.loc[valid, "price_group_median"].fillna(0).clip(lower=1).to_numpy()
        generic_fit = -np.abs(np.log1p(candidate_price) - np.log1p(group_median))
        signals = {
            "generic_low_price": (-candidate_price, None),
            "generic_median_price_fit": (generic_fit, None),
            "buyer_price_fit": (buyer.loc[valid, "buyer_price_fit"].fillna(0).to_numpy(), None),
            "buyer_price_fit_confidence": (buyer.loc[valid, "buyer_price_fit"].fillna(0).to_numpy(), confidence),
            "buyer_price_rank_near_history": (-buyer.loc[valid, "buyer_price_rank_distance"].fillna(1).to_numpy(), None),
        }
        day_out = {"baseline": float(before.mean()), "signals": {}}
        for name, (value, gate) in signals.items():
            signal_rank = ranks(value, vk.search_id)
            if gate is not None:
                signal_rank *= gate
            trials = {}
            for weight in (0.025, 0.05, 0.1):
                after = per_search_ndcg(vk, vy, current + weight * signal_rank)
                delta = after - before
                trials[str(weight)] = {"ndcg": float(after.mean()),
                                       "uplift": float(delta.mean()),
                                       "paired_se": float(delta.std(ddof=1) / np.sqrt(len(delta)))}
            day_out["signals"][name] = trials
            print(f"day {day}, {name}: {trials}", flush=True)
        outcome[str(day)] = day_out
    return outcome


def model_experiment(base: pd.DataFrame, keys: pd.DataFrame,
                     y: np.ndarray, extra: pd.DataFrame,
                     buyer: pd.DataFrame, matching: pd.DataFrame,
                     output: Path, threads: int) -> dict:
    x = pd.concat([base, extra], axis=1)
    enhanced = pd.concat([x, buyer], axis=1)
    params = {
        "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.045,
        "num_leaves": 31, "min_data_in_leaf": 300, "feature_fraction": 0.85,
        "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0,
        "verbosity": -1, "num_threads": threads, "seed": 42,
    }
    outcome = {}
    for day in (3, 4):
        train = keys.day.lt(day).to_numpy()
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        current = incumbent_with_bonuses(base, x, keys, y, valid, day, matching, extra)
        sample_weight = np.where(y[train] == 3, 3.0, 1.0)
        result = {"baseline_ensemble": ndcg10(vk, vy, current)}
        for name, frame in (("control", x), ("buyer_features", enhanced)):
            data = lgb.Dataset(frame.loc[train], label=(y[train] > 0).astype("uint8"),
                               weight=sample_weight,
                               categorical_feature=["category", "location_id"])
            model = lgb.train(params, data, num_boost_round=150)
            model.save_model(str(output / f"{name}_day{day}.txt"))
            pred = model.predict(frame.loc[valid], num_threads=threads)
            rank = ranks(pred, vk.search_id)
            result[name] = {"alone": ndcg10(vk, vy, pred),
                            "blend_0.1": ndcg10(vk, vy, 0.9 * current + 0.1 * rank),
                            "blend_0.25": ndcg10(vk, vy, 0.75 * current + 0.25 * rank)}
            if name == "buyer_features":
                result[name]["new_feature_split_counts"] = {
                    key: int(value) for key, value in zip(
                        model.feature_name(), model.feature_importance("split"))
                    if key in FEATURES
                }
            print(f"day {day}, {name}: {result[name]}", flush=True)
        outcome[str(day)] = result
    return outcome


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--mode", choices=("direct", "model", "both"), default="both")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    output = Path("outputs/buyer_features")
    output.mkdir(parents=True, exist_ok=True)
    base, keys, y = load_features(args.data_dir / "train.csv.gz",
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    matching = pd.read_pickle("outputs/text_matching/train_features.pkl")
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    buyer = build_features(base, keys)
    results = {}
    if args.mode in ("direct", "both"):
        results["direct"] = direct_experiment(base, keys, y, extra, buyer, matching)
    if args.mode in ("model", "both"):
        results["model"] = model_experiment(base, keys, y, extra, buyer, matching,
                                            output, args.threads)
    (output / f"metrics_{args.mode}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
