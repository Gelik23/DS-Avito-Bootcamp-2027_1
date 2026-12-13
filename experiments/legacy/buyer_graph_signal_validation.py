"""Скрипт проверяет изменение pctr в связанных выдачах с разными запросами."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from future_pctr_leak_validation import build_feature
from leakage_diagnostics import load_days
from solution import ndcg10


OUT = Path("outputs/buyer_graph_signal_validation.json")


def buyer_components(data: pd.DataFrame) -> np.ndarray:
    ids, row_search = pd.factorize(data.search_id, sort=False)
    n_searches = int(ids.max()) + 1
    anchor = np.rint((data.item_age_days.to_numpy() * 24
                      - data.user_logcat_hours_since_view.to_numpy()) / 0.01)
    valid = np.isfinite(anchor)
    edges = pd.DataFrame({"item": data.item_id.to_numpy()[valid],
                          "anchor": anchor[valid].astype(np.int64),
                          "search": ids[valid]})
    first = edges.groupby(["item", "anchor"], sort=False).search.transform("first").to_numpy()
    parent = np.arange(n_searches, dtype=np.int32)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for a, b in zip(first, edges.search.to_numpy()):
        x, y = find(int(a)), find(int(b))
        if x != y:
            parent[y] = x
    roots = np.array([find(i) for i in range(n_searches)], dtype=np.int32)
    return roots[ids]


def graph_feature(data: pd.DataFrame) -> pd.DataFrame:
    ordered = data.copy()
    ordered["buyer"] = buyer_components(data)
    ordered["rank"] = ordered.groupby("search_id", sort=False).pctr.rank(pct=True)
    ordered = ordered.sort_values(["buyer", "item_id", "item_age_days"], kind="stable")
    grouped = ordered.groupby(["buyer", "item_id"], sort=False)
    next_pctr = grouped.pctr.shift(-1)
    next_rank = grouped["rank"].shift(-1)
    next_query = grouped["query"].shift(-1)
    result = pd.DataFrame(index=ordered.index)
    result["any_pctr_delta"] = (next_pctr - ordered.pctr).clip(lower=0).fillna(0)
    result["any_rank_delta"] = (next_rank - ordered["rank"]).clip(lower=0).fillna(0)
    cross = ordered["query"].ne(next_query)
    result["cross_query_pctr_delta"] = result.any_pctr_delta.where(cross, 0)
    result["cross_query_rank_delta"] = result.any_rank_delta.where(cross, 0)
    return result.sort_index()


def evaluate(data: pd.DataFrame, incumbent: np.ndarray) -> dict:
    baseline_feature = build_feature(data)
    query_delta = baseline_feature.latest_rank_delta.to_numpy()
    item_delta = baseline_feature.item_latest_rank_delta.to_numpy()
    current = incumbent + 4 * query_delta + 1.5 * item_delta * (query_delta == 0)
    graph = graph_feature(data)
    target = data.target.to_numpy()
    keys = data[["search_id", "item_id"]]
    result = {"rows": len(data), "positive_rows": int((target > 0).sum()),
              "latest_baseline": ndcg10(keys, target, current), "features": {}}
    for col in graph.columns:
        values = graph[col].to_numpy()
        weights = [5, 10, 20, 40] if "pctr" in col else [0.25, 0.5, 1, 2]
        result["features"][col] = {
            "available_rows": int((values > 0).sum()),
            "available_positive_rows": int(((values > 0) & (target > 0)).sum()),
            "scores": {str(w): ndcg10(keys, target, current + w * values) for w in weights},
        }
    return result


def main() -> None:
    data = load_days()
    results = {}
    for day in [3, 4]:
        day_data = data.loc[data.day == day]
        incumbent = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        searches = day_data.search_id.drop_duplicates().to_numpy()
        results[str(day)] = {}
        for seed in [11, 23, 37]:
            chosen = np.random.default_rng(seed).choice(
                searches, size=round(len(searches) / 3), replace=False)
            mask = day_data.search_id.isin(chosen).to_numpy()
            results[str(day)][str(seed)] = evaluate(day_data.loc[mask], incumbent[mask])
            print(day, seed, results[str(day)][str(seed)], flush=True)
            OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
