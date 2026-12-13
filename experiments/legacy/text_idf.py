"""Модуль оценивает важность слов в запросе и заголовке."""
from __future__ import annotations

import math
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

TOKEN = re.compile(r"[\w]+", flags=re.UNICODE)
FEATURES = (
    "idf_query_coverage", "idf_title_coverage", "idf_match_sum",
    "idf_max_missing_query", "idf_prefix_query_coverage",
)


def tokenize(value: str) -> set[str]:
    return set(TOKEN.findall(value.lower()))


def build_idf(train_source: Path, cache: Path) -> tuple[dict[str, float], dict[str, float]]:
    if cache.exists():
        with cache.open("rb") as file:
            return pickle.load(file)
    word_df: Counter[str] = Counter()
    prefix_df: Counter[str] = Counter()
    n = 0
    for chunk in pd.read_csv(train_source, usecols=["title"], dtype="string", chunksize=200_000):
        for title in chunk.title.fillna(""):
            words = tokenize(title)
            word_df.update(words)
            prefix_df.update({word[:4] for word in words})
        n += len(chunk)
        print(f"idf corpus: {n:,} titles", flush=True)
    word_idf = {word: math.log1p((n + 1) / (count + 1)) for word, count in word_df.items()}
    prefix_idf = {prefix: math.log1p((n + 1) / (count + 1)) for prefix, count in prefix_df.items()}
    with cache.open("wb") as file:
        pickle.dump((word_idf, prefix_idf), file)
    return word_idf, prefix_idf


def build_features(source: Path, cache: Path, word_idf: dict[str, float],
                   prefix_idf: dict[str, float]) -> pd.DataFrame:
    if cache.exists():
        return pd.read_pickle(cache)
    blocks = []
    for chunk in pd.read_csv(source, usecols=["query", "title"], dtype="string", chunksize=200_000):
        out = {name: np.empty(len(chunk), dtype="float32") for name in FEATURES}
        query_cache: dict[str, tuple[set[str], dict[str, float], set[str], dict[str, float]]] = {}
        for i, (query, title) in enumerate(zip(chunk["query"].fillna(""), chunk["title"].fillna(""))):
            cached = query_cache.get(query)
            if cached is None:
                qw = tokenize(query)
                qp = {word[:4] for word in qw}
                cached = (qw, {word: word_idf.get(word, 14.0) for word in qw},
                          qp, {prefix: prefix_idf.get(prefix, 14.0) for prefix in qp})
                query_cache[query] = cached
            qw, qweights, qp, pweights = cached
            tw = tokenize(title)
            overlap = qw & tw
            matched = sum(qweights[word] for word in overlap)
            total_query = sum(qweights.values())
            total_title = sum(word_idf.get(word, 14.0) for word in tw)
            missing = qw - tw
            tp = {word[:4] for word in tw}
            prefix_matched = sum(pweights[prefix] for prefix in qp & tp)
            out["idf_query_coverage"][i] = matched / max(total_query, 1e-6)
            out["idf_title_coverage"][i] = matched / max(total_title, 1e-6)
            out["idf_match_sum"][i] = matched
            out["idf_max_missing_query"][i] = max((qweights[word] for word in missing), default=0.0)
            out["idf_prefix_query_coverage"][i] = prefix_matched / max(sum(pweights.values()), 1e-6)
        blocks.append(pd.DataFrame(out))
        print(f"idf features: {sum(len(block) for block in blocks):,} rows", flush=True)
    data = pd.concat(blocks, ignore_index=True)
    data.to_pickle(cache)
    return data
