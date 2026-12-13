"""Скрипт проверяет расчет метрики и пользу скрытых идентификаторов."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from solution import load_features, ndcg10


def manual_ndcg(frame: pd.DataFrame) -> float:
    values = []
    for _, group in frame.groupby("search_id"):
        actual = group.sort_values(["score", "item_id"], ascending=[False, True]).target.to_numpy()[:10]
        ideal = np.sort(group.target.to_numpy())[::-1][:10]
        discount = 1 / np.log2(np.arange(len(actual)) + 2)
        values.append(float((actual * discount).sum() / (ideal * discount).sum()))
    return float(np.mean(values))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    base, keys, y = load_features(args.data_dir / "train.csv.gz",
                                  Path("outputs/train_features.pkl"))
    for day in (3, 4):
        train = keys.day.lt(day).to_numpy()
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        random = np.random.default_rng(42 + day).random(len(vk))
        print(f"day {day}: lexicographic={ndcg10(vk, vy, np.zeros(len(vk))):.8f}, "
              f"random={ndcg10(vk, vy, random):.8f}, "
              f"pctr={ndcg10(vk, vy, base.loc[valid, 'pctr'].to_numpy()):.8f}", flush=True)
        for size in (1, 2, 3):
            past_prefix = keys.loc[train, "item_id"].str.slice(0, size)
            valid_prefix = vk.item_id.str.slice(0, size)
            stats = pd.DataFrame({"prefix": past_prefix.to_numpy(),
                                  "action": (y[train]>0).astype("int8")}).groupby("prefix").action.agg(["sum", "count"])
            prior = (y[train]>0).mean()
            rate = (stats["sum"]+100*prior)/(stats["count"]+100)
            prediction = valid_prefix.map(rate).fillna(prior).to_numpy(dtype=float)
            print(f"day {day}: item prefix {size} NDCG={ndcg10(vk,vy,prediction):.8f}", flush=True)
        frame = vk[["search_id", "item_id"]].copy()
        frame["target"] = vy
        frame["score"] = base.loc[valid, "pctr"].to_numpy()
        active = frame.groupby("search_id").target.max()
        sample = frame.loc[frame.search_id.isin(active[active>0].index[:100])]
        direct = manual_ndcg(sample)
        vectorized = ndcg10(sample[["search_id", "item_id"]],
                            sample.target.to_numpy(), sample.score.to_numpy())
        print(f"day {day}: independent_metric_error={abs(direct-vectorized):.3g}", flush=True)


if __name__ == "__main__":
    main()
