"""Скрипт оценивает связи между выдачами по возрасту объявления и истории просмотров."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from leakage_diagnostics import load_days


OUT = Path("outputs/buyer_graph_diagnostics.json")


def analyze(data: pd.DataFrame) -> dict:
    searches = data.drop_duplicates("search_id")[["search_id", "query", "location_id"]].reset_index(drop=True)
    search_code = pd.Index(searches.search_id)
    row_code = search_code.get_indexer(data.search_id)
    history = data.user_logcat_hours_since_view.notna().to_numpy()
    anchor = np.rint((data.item_age_days.to_numpy() * 24
                      - data.user_logcat_hours_since_view.to_numpy()) / 0.01)
    links = pd.DataFrame({"item_id": data.item_id.to_numpy()[history],
                          "anchor": anchor[history].astype(np.int64),
                          "search": row_code[history],
                          "query": data["query"].to_numpy()[history],
                          "user_views": data.user_views_7d.to_numpy()[history],
                          "location": data.location_id.to_numpy()[history]})
    grouped = links.groupby(["item_id", "anchor"], sort=False)
    group_size = grouped.search.transform("nunique")
    links = links.loc[group_size > 1].copy()
    grouped = links.groupby(["item_id", "anchor"], sort=False)
    first = grouped.search.transform("first").to_numpy()
    linked = links.search.to_numpy()
    q_nunique = grouped["query"].transform("nunique").to_numpy()
    views_nunique = grouped["user_views"].transform("nunique").to_numpy()
    location_nunique = grouped["location"].transform("nunique").to_numpy()
    parent = np.arange(len(searches), dtype=np.int32)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for left, right in zip(first, linked):
        a, b = find(int(left)), find(int(right))
        if a != b:
            parent[b] = a
    components = np.array([find(i) for i in range(len(parent))], dtype=np.int32)
    counts = pd.Series(components).value_counts()
    linked_searches = int((pd.Series(components).map(counts) > 1).sum())
    component_query_counts = searches.groupby(components).query.nunique()
    search_user_views = data.drop_duplicates("search_id").user_views_7d.reset_index(drop=True)
    component_views_counts = search_user_views.groupby(components).nunique()
    return {
        "searches": len(searches), "rows_with_history_clock": int(history.sum()),
        "searches_in_linked_components": linked_searches,
        "linked_fraction": linked_searches / len(searches),
        "cross_query_link_rows": int((q_nunique > 1).sum()),
        "cross_query_searches": int(links.loc[q_nunique > 1, "search"].nunique()),
        "cross_query_link_rows_same_user_views": int(((q_nunique > 1) & (views_nunique == 1)).sum()),
        "cross_query_link_rows_same_location": int(((q_nunique > 1) & (location_nunique == 1)).sum()),
        "components_with_two_or_more_queries": int((component_query_counts > 1).sum()),
        "searches_in_multi_query_components": int(
            pd.Series(components).map(component_query_counts).gt(1).sum()),
        "searches_in_components_with_diverse_user_views": int(
            pd.Series(components).map(component_views_counts).gt(1).sum()),
        "largest_component_searches": int(counts.max()),
        "component_size_quantiles_for_linked": {str(q): float(v) for q, v in
            pd.Series(components).map(counts).loc[lambda x: x > 1].quantile(
                [0.25, 0.5, 0.75, 0.9, 0.99]).items()},
    }


def main() -> None:
    data = load_days()
    result = {}
    for day in [3, 4]:
        result[str(day)] = analyze(data.loc[data.day == day])
        print(day, result[str(day)], flush=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
