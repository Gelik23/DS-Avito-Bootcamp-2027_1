"""Скрипт проверяет, помогает ли история категорий покупателя ранжировать объявления."""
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


def metrics(before: np.ndarray, after: np.ndarray, varying: np.ndarray) -> dict:
    difference = after - before
    return {
        "overall_ndcg": float(after.mean()),
        "overall_uplift": float(difference.mean()),
        "paired_se": float(difference.std(ddof=1) / np.sqrt(len(difference))),
        "varying_searches": int(varying.sum()),
        "varying_ndcg": float(after[varying].mean()),
        "varying_uplift": float(difference[varying].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    base, keys, y = load_features(args.data_dir / "train.csv.gz",
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    matching = pd.read_pickle("outputs/text_matching/train_features.pkl")
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra], axis=1)
    outcome = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        vb = base.loc[valid]
        current = incumbent_with_bonuses(base, x, keys, y, valid, day, matching, extra)
        before = per_search_ndcg(vk, vy, current)
        grouped = vb.user_logcat_views_7d.groupby(vk.search_id).nunique(dropna=False)
        active = pd.Series(vy, index=vk.search_id.to_numpy()).groupby(level=0).max().gt(0)
        varying = grouped.loc[active.index[active]].gt(1).to_numpy()
        signals = {
            "logcat_views": np.log1p(vb.user_logcat_views_7d.fillna(0).clip(lower=0).to_numpy()),
            "logcat_share": vb.user_logcat_view_share_7d.fillna(0).to_numpy(),
            "logcat_recent": -np.log1p(vb.user_logcat_hours_since_view.fillna(999).clip(lower=0).to_numpy()),
        }
        day_out = {"baseline": float(before.mean()),
                   "active_searches": int(len(before)),
                   "active_varying_searches": int(varying.sum()),
                   "signals": {}}
        for name, value in signals.items():
            rank = ranks(value, vk.search_id)
            trials = {}
            for weight in (0.05, 0.1, 0.2):
                after = per_search_ndcg(vk, vy, current + weight * rank)
                trials[str(weight)] = metrics(before, after, varying)
            day_out["signals"][name] = trials
            print(f"day {day}, {name}: {trials}", flush=True)
        outcome[str(day)] = day_out
    output = Path("outputs/buyer_features/logcat_metrics.json")
    output.write_text(json.dumps(outcome, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
