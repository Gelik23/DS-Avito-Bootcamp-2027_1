"""Скрипт проверяет пользу истории покупателя поверх ансамбля."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from buyer_graph_future import future_pctr_delta
from intra_search_validation import rank
from solution import load_features, ndcg10


def main() -> None:
    base, keys, y = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    context = pd.read_pickle("outputs/pctr_context/train_fold3.pkl")
    latest = pd.read_pickle("outputs/pctr_context/train_fold3_latest.pkl")
    rare = pd.read_pickle("outputs/rare_query_match_train.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra, context], axis=1)
    results = {}
    for day in (3, 4):
        day_mask = keys.day.eq(day).to_numpy()
        all_ids = keys.search_id.to_numpy()[day_mask]
        codes = pd.factorize(all_ids, sort=False)[0]
        keep = codes % 3 == 0
        selected = np.flatnonzero(day_mask)[keep]
        vk, vy = keys.iloc[selected].reset_index(drop=True), y[selected]
        old = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")[keep]
        delta = latest.iloc[selected].latest_delta.to_numpy()
        model = lgb.Booster(model_file=f"outputs/pctr_context/context_fold_model_day{day}.txt")
        cr = rank(model.predict(x.iloc[selected], num_threads=8), vk.search_id)
        rr = rank(rare.iloc[selected].rare_exact_query_match.to_numpy(), vk.search_id)
        peer = np.load(f"outputs/similar_candidate_pred_day{day}_250.npy")[keep]
        pr = rank(peer, vk.search_id)
        current = 0.75 * (old + 4.0 * delta) + 0.25 * cr + 0.1 * pr + 0.03 * rr
        buyer = future_pctr_delta(base.iloc[selected], vk)
        row = {"current": ndcg10(vk, vy, current),
               "current_buyer": ndcg10(vk, vy, current + 15 * buyer)}
        for mode in ("query", "adaptive", "global"):
            signal = pd.read_pickle(f"outputs/session_fingerprint/day{day}_{mode}.pkl")
            raw = np.maximum(0, signal.jump.to_numpy())
            rel = np.maximum(0, signal.relative_jump.to_numpy())
            for weight in (4, 10, 20, 40):
                row[f"{mode}_raw_{weight}"] = ndcg10(vk, vy, current + 15 * buyer + weight * raw)
            for weight in (1, 2, 4, 6):
                row[f"{mode}_rel_{weight}"] = ndcg10(vk, vy, current + 15 * buyer + weight * rel)
            for w_raw, w_rel in ((10, 1), (10, 2), (20, 1), (20, 2)):
                row[f"{mode}_combo_{w_raw}_{w_rel}"] = ndcg10(
                    vk, vy, current + 15 * buyer + w_raw * raw + w_rel * rel)
        results[str(day)] = row
        print(day, row, flush=True)
    Path("outputs/session_fingerprint/incremental.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
