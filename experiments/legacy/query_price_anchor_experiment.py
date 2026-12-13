"""Скрипт проверяет пользу прошлых цен открытых объявлений по запросу."""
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


def score_metrics(before: np.ndarray, after: np.ndarray) -> dict:
    delta = after - before
    return {"ndcg": float(after.mean()), "uplift": float(delta.mean()),
            "paired_se": float(delta.std(ddof=1) / np.sqrt(len(delta)))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    base, keys, y = load_features(args.data_dir / "train.csv.gz",
                                  Path("outputs/train_features.pkl"))
    queries = pd.read_csv(args.data_dir / "train.csv.gz", usecols=["query"],
                          dtype="string")["query"].fillna("")
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    matching = pd.read_pickle("outputs/text_matching/train_features.pkl")
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra], axis=1)
    log_price = np.log1p(base.price.clip(lower=0).to_numpy())
    outcome = {}
    for day in (3, 4):
        train = keys.day.lt(day).to_numpy()
        valid = keys.day.eq(day).to_numpy()
        clicked = train & (y > 0) & np.isfinite(log_price)
        stats = pd.DataFrame({"query": queries.loc[clicked].to_numpy(),
                              "log_price": log_price[clicked]}).groupby(
                                  "query", sort=False).log_price.agg(["mean", "count"])
        vk, vy = keys.loc[valid], y[valid]
        vb = base.loc[valid]
        current = incumbent_with_bonuses(base, x, keys, y, valid, day, matching, extra)
        before = per_search_ndcg(vk, vy, current)
        q = queries.loc[valid]
        count = q.map(stats["count"]).fillna(0).to_numpy()
        mean = q.map(stats["mean"]).to_numpy()
        candidate_median = np.log1p(vb.price_group_median.clip(lower=0).to_numpy())
        logp = log_price[valid]
        gate = np.where(count >= 3, count / (count + 5), 0)
        query_anchor = np.where(np.isfinite(mean), mean, candidate_median)
        signals = {
            "query_clicked_price": -np.abs(logp - query_anchor),
            "candidate_set_median": -np.abs(logp - candidate_median),
        }
        day_out = {"baseline": float(before.mean()),
                   "rows_with_3_prior_query_clicks": int((count >= 3).sum()),
                   "signals": {}}
        for name, value in signals.items():
            rank = ranks(np.nan_to_num(value, nan=-999), vk.search_id) * gate
            trials = {}
            for weight in (0.05, 0.1, 0.2):
                trials[str(weight)] = score_metrics(
                    before, per_search_ndcg(vk, vy, current + weight * rank))
            day_out["signals"][name] = trials
            print(f"day {day}, {name}: {trials}", flush=True)
        outcome[str(day)] = day_out
    output = Path("outputs/buyer_features/query_price_anchor.json")
    output.write_text(json.dumps(outcome, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
