"""Скрипт проверяет связь истории покупателя с поздним изменением pctr."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from session_fingerprint import build_delta
from solution import ndcg10


def main() -> None:
    root = Path("outputs/session_fingerprint")
    root.mkdir(exist_ok=True, parents=True)
    raw = pd.read_pickle("outputs/train_features.pkl")
    keys = raw[["search_id", "item_id", "day"]]
    y = raw.target.to_numpy()
    query = pd.read_csv("/Users/angelinatitova/Downloads/train.csv.gz",
                        usecols=["query"], dtype="string")["query"].fillna("")
    raw["query"] = query
    results = {}
    for day in (3, 4):
        day_mask = keys.day.eq(day).to_numpy()
        all_ids = keys.search_id.to_numpy()[day_mask]
        search_codes = pd.factorize(all_ids, sort=False)[0]
        keep = (search_codes % 3 == 0)
        selected = np.flatnonzero(day_mask)[keep]
        frame = raw.iloc[selected].reset_index(drop=True)
        vk = keys.iloc[selected].reset_index(drop=True)
        vy = y[selected]
        incumbent = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")[keep]
        row = {"rows": len(frame), "base": ndcg10(vk, vy, incumbent)}
        for mode in ("query", "adaptive", "global"):
            signal = build_delta(frame, mode)
            row[f"coverage_{mode}"] = int(signal.has_next.sum())
            row[f"positive_coverage_{mode}"] = int(((vy > 0) & signal.has_next.gt(0)).sum())
            for kind in ("jump", "relative_jump"):
                values = np.maximum(0, signal[kind].to_numpy())
                for weight in (1, 4, 10, 20):
                    row[f"{mode}_{kind}_{weight}"] = ndcg10(vk, vy, incumbent + weight * values)
            signal.to_pickle(root / f"day{day}_{mode}.pkl")
        results[str(day)] = row
        print(day, row, flush=True)
    (root / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
