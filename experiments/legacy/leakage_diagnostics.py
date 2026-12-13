"""Скрипт ищет следы прежних действий в более поздних показах."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE = Path("/Users/angelinatitova/Downloads/train.csv.gz")
OUTPUT = Path("outputs/leakage_diagnostics.json")
COLS = [
    "search_id", "item_id", "day", "query", "category", "location_id",
    "item_age_days", "pctr", "target", "user_known", "user_views_7d",
    "user_logcat_views_7d", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "user_item_views_7d", "user_item_hours_since_view",
]


def load_days() -> pd.DataFrame:
    blocks = []
    for chunk in pd.read_csv(SOURCE, usecols=COLS, chunksize=250_000):
        part = chunk.loc[chunk.day.isin([3, 4])].copy()
        if len(part):
            blocks.append(part)
    return pd.concat(blocks, ignore_index=True)


def as_float(value: float | int) -> float:
    return float(value) if pd.notna(value) else float("nan")


def binary_auc(label: pd.Series, score: pd.Series) -> float:
    positive = label.to_numpy(dtype=bool)
    rank = score.rank(method="average").to_numpy()
    n_pos = int(positive.sum())
    n_neg = len(positive) - n_pos
    return float((rank[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def diagnose_day(frame: pd.DataFrame) -> dict:
    out: dict = {"rows": len(frame), "searches": int(frame.search_id.nunique())}
    search = frame.drop_duplicates("search_id").copy()
    out["search_level_history_varies_within_search"] = {}
    for col in ["user_views_7d", "user_logcat_views_7d", "user_logcat_hours_since_view"]:
        out["search_level_history_varies_within_search"][col] = int(
            (frame.groupby("search_id", sort=False)[col].nunique(dropna=False) > 1).sum()
        )

    fingerprint_cols = ["query", "category", "location_id", "user_known",
                        "user_views_7d", "user_logcat_views_7d",
                        "user_logcat_median_view_price_7d"]
    fingerprints = search.groupby(fingerprint_cols, dropna=False, sort=False).search_id.transform("size")
    out["fingerprint"] = {
        "search_fraction_in_repeated_group": float(np.mean(fingerprints > 1)),
        "repeated_groups": int((search.loc[fingerprints > 1].groupby(fingerprint_cols, dropna=False).size() > 1).sum()),
        "max_group_size": int(fingerprints.max()),
    }

    keys = ["query", "category", "location_id", "item_id"]
    frame = frame.sort_values(keys + ["item_age_days"], kind="stable").copy()
    grouped = frame.groupby(keys, sort=False, dropna=False)
    for col in ["pctr", "item_age_days", "target", "search_id", "user_views_7d",
                "user_logcat_views_7d", "user_logcat_hours_since_view",
                "user_logcat_median_view_price_7d", "user_item_views_7d"]:
        frame["next_" + col] = grouped[col].shift(-1)
        frame["prev_" + col] = grouped[col].shift(1)
    valid = frame.next_search_id.notna() & frame.search_id.ne(frame.next_search_id)
    pairs = frame.loc[valid].copy()
    pairs["age_gap_hours"] = (pairs.next_item_age_days - pairs.item_age_days) * 24
    pairs = pairs.loc[pairs.age_gap_hours > 0]
    pairs["future_pctr_delta"] = pairs.next_pctr - pairs.pctr
    pairs["past_pctr_delta"] = pairs.pctr - pairs.prev_pctr
    pairs["history_clock_residual"] = (
        pairs.next_user_logcat_hours_since_view - pairs.user_logcat_hours_since_view
        - pairs.age_gap_hours
    )
    pair_output = {"consecutive_pairs": len(pairs), "distinct_search_pairs": int(
        pairs[["search_id", "next_search_id"]].drop_duplicates().shape[0])}

    for condition, mask in {
        "all": np.ones(len(pairs), dtype=bool),
        "within_1h": pairs.age_gap_hours.le(1).to_numpy(),
        "within_24h": pairs.age_gap_hours.le(24).to_numpy(),
    }.items():
        subset = pairs.loc[mask]
        if len(subset) < 10:
            continue
        result = {"n": len(subset), "positive_rate": float(np.mean(subset.target > 0))}
        for label, ymask in {"zero": subset.target.eq(0), "click": subset.target.eq(1),
                             "contact": subset.target.eq(3)}.items():
            vals = subset.loc[ymask, "future_pctr_delta"].dropna()
            result[label] = {"n": len(vals), "delta_mean": as_float(vals.mean()),
                             "delta_median": as_float(vals.median()),
                             "delta_positive_fraction": as_float((vals > 0).mean())}
        for field in ["pctr", "next_pctr", "future_pctr_delta", "past_pctr_delta"]:
            nonnull = subset[field].notna()
            if nonnull.sum() > 100 and subset.loc[nonnull, "target"].gt(0).nunique() == 2:
                result["auc_" + field] = binary_auc(
                    subset.loc[nonnull, "target"].gt(0), subset.loc[nonnull, field])
        bins = pd.qcut(subset.pctr, 10, labels=False, duplicates="drop")
        residual = subset.future_pctr_delta - subset.groupby(bins).future_pctr_delta.transform("mean")
        result["future_delta_residual_positive_mean"] = as_float(residual[subset.target > 0].mean())
        result["future_delta_residual_zero_mean"] = as_float(residual[subset.target == 0].mean())
        pair_output[condition] = result

    equal_fingerprint = (
        pairs.user_views_7d.eq(pairs.next_user_views_7d)
        & pairs.user_logcat_views_7d.eq(pairs.next_user_logcat_views_7d)
        & pairs.user_logcat_median_view_price_7d.eq(pairs.next_user_logcat_median_view_price_7d)
    )
    for label, mask in {"all": np.ones(len(pairs), dtype=bool),
                        "same_history_counts_and_median": equal_fingerprint.to_numpy()}.items():
        subset = pairs.loc[mask]
        residual = subset.history_clock_residual.dropna().abs()
        pair_output["clock_" + label] = {
            "n": len(subset), "with_history_clock": len(residual),
            "within_1min": int((residual < 1 / 60).sum()),
            "within_10min": int((residual < 1 / 6).sum()),
            "within_1h": int((residual < 1).sum()),
            "median_abs_error_hours": as_float(residual.median()),
            "previous_positive_rate": as_float((subset.target > 0).mean()),
            "next_positive_rate": as_float((subset.next_target > 0).mean()),
        }
    same_clock = pairs.history_clock_residual.abs() < 1 / 60
    transitions = {}
    for label, mask in {"all": np.ones(len(pairs), dtype=bool),
                        "same_clock": same_clock.to_numpy()}.items():
        subset = pairs.loc[mask]
        transitions[label] = {}
        for field in ["user_item_views_7d", "user_views_7d", "user_logcat_views_7d"]:
            delta = subset["next_" + field] - subset[field]
            transitions[label][field] = {}
            for target in [0, 1, 3]:
                chosen = delta[subset.target == target].dropna()
                transitions[label][field][str(target)] = {
                    "n": len(chosen), "up_fraction": as_float((chosen > 0).mean()),
                    "same_fraction": as_float((chosen == 0).mean()),
                    "mean_delta": as_float(chosen.mean()),
                }
    pair_output["history_transitions"] = transitions
    out["repeated_item"] = pair_output
    return out


def main() -> None:
    frame = load_days()
    result = {}
    for day in [3, 4]:
        result[str(day)] = diagnose_day(frame.loc[frame.day == day])
        print(json.dumps({str(day): result[str(day)]}, ensure_ascii=False, indent=2), flush=True)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
