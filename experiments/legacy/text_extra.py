"""Модуль считает дополнительные совпадения запроса и заголовка."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

TOKEN = re.compile(r"[\w]+", flags=re.UNICODE)
FEATURES = ("char3_query_coverage", "char3_title_coverage", "stem_query_coverage", "number_coverage")


def grams(words: list[str]) -> set[str]:
    return {f" {word} "[i:i + 3] for word in words for i in range(len(word))}


def build_text_features(source: Path, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_pickle(cache)
    blocks = []
    for chunk in pd.read_csv(source, usecols=["query", "title"], dtype="string", chunksize=200_000):
        out = {name: np.empty(len(chunk), dtype="float32") for name in FEATURES}
        query_cache: dict[str, tuple[set[str], set[str], set[str]]] = {}
        for i, (query, title) in enumerate(zip(chunk["query"].fillna(""), chunk["title"].fillna(""))):
            query, title = query.lower(), title.lower()
            cached = query_cache.get(query)
            if cached is None:
                qw = TOKEN.findall(query)
                cached = (grams(qw), {w[:4] for w in qw}, {w for w in qw if any(c.isdigit() for c in w)})
                query_cache[query] = cached
            qg, qs, qn = cached
            tw = TOKEN.findall(title)
            tg = grams(tw)
            ts = {w[:4] for w in tw}
            tn = set(tw)
            overlap = len(qg & tg)
            out["char3_query_coverage"][i] = overlap / max(len(qg), 1)
            out["char3_title_coverage"][i] = overlap / max(len(tg), 1)
            out["stem_query_coverage"][i] = len(qs & ts) / max(len(qs), 1)
            out["number_coverage"][i] = len(qn & tn) / max(len(qn), 1)
        blocks.append(pd.DataFrame(out))
        print(f"extra text: {sum(len(b) for b in blocks):,}", flush=True)
    data = pd.concat(blocks, ignore_index=True)
    data.to_pickle(cache)
    return data
