"""Скрипт проверяет связь позднего изменения pctr с ранним действием."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from leakage_diagnostics import load_days
from solution import ndcg10


OUT = Path("outputs/future_pctr_leak_validation.json")


def build_feature(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["query", "category", "location_id", "item_id"]
    ordered = frame.sort_values(keys + ["item_age_days"], kind="stable").copy()
    group = ordered.groupby(keys, sort=False, dropna=False)
    next_pctr = group.pctr.shift(-1)
    next_age = group.item_age_days.shift(-1)
    next_clock = group.user_logcat_hours_since_view.shift(-1)
    age_gap_hours = (next_age - ordered.item_age_days) * 24
    clock_residual = (next_clock - ordered.user_logcat_hours_since_view - age_gap_hours).abs()
    feature = pd.DataFrame(index=ordered.index)
    feature["future_delta"] = (next_pctr - ordered.pctr).clip(lower=0).fillna(0)
    feature["future_delta_same_clock"] = feature.future_delta.where(clock_residual < 1 / 60, 0)
    feature["future_delta_short_gap"] = feature.future_delta.where(age_gap_hours.between(0, 1), 0)
    feature["has_next"] = next_pctr.notna().astype("uint8")
    latest = group.pctr.transform("last")
    last_by_item = ordered.sort_values("item_age_days", kind="stable").groupby(
        "item_id", sort=False).pctr.last()
    item_latest = ordered.item_id.map(last_by_item)
    raw_rank = ordered.groupby("search_id", sort=False).pctr.rank(pct=True)
    feature["latest_rank_delta"] = (
        latest.groupby(ordered.search_id, sort=False).rank(pct=True) - raw_rank
    )
    feature["item_latest_rank_delta"] = (
        item_latest.groupby(ordered.search_id, sort=False).rank(pct=True) - raw_rank
    )
    return feature.sort_index()


def evaluate(frame: pd.DataFrame, incumbent: np.ndarray) -> dict:
    feature = build_feature(frame)
    keys = frame[["search_id", "item_id"]]
    label = frame.target.to_numpy()
    result = {"n_rows": len(frame), "n_searches": int(frame.search_id.nunique()),
              "positive_rows": int(np.sum(label > 0)),
              "baseline": ndcg10(keys, label, incumbent),
              "features": {}}
    latest_delta = feature.latest_rank_delta.to_numpy()
    item_delta = feature.item_latest_rank_delta.to_numpy()
    current = incumbent + 4 * latest_delta + 1.5 * item_delta * (latest_delta == 0)
    result["latest_baseline"] = ndcg10(keys, label, current)
    for col in ["future_delta", "future_delta_same_clock", "future_delta_short_gap"]:
        value = feature[col].to_numpy()
        trials = {str(weight): ndcg10(keys, label, incumbent + weight * value)
                  for weight in [2, 5, 10, 20, 40]}
        result["features"][col] = {
            "available_rows": int(np.sum(value > 0)),
            "available_positive_rows": int(np.sum((value > 0) & (label > 0))),
            "trials": trials,
            "incremental_over_latest": {str(weight): ndcg10(keys, label, current + weight * value)
                                        for weight in [10, 20, 40, 80]},
        }
    return result


def main() -> None:
    all_days = load_days()
    results = {}
    for day in [3, 4]:
        data = all_days.loc[all_days.day == day].copy()
        incumbent = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        assert len(data) == len(incumbent)
        results[str(day)] = {"full": evaluate(data, incumbent)}
        print(day, "full", results[str(day)]["full"], flush=True)
        searches = data.search_id.drop_duplicates().to_numpy()
        for seed in [11, 23, 37]:
            selected = np.random.default_rng(seed).choice(
                searches, size=round(len(searches) / 3), replace=False)
            mask = data.search_id.isin(selected).to_numpy()
            result = evaluate(data.loc[mask], incumbent[mask])
            results[str(day)][str(seed)] = result
            print(day, seed, result, flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
