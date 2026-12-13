"""Модуль считает совпадение редких слов запроса с заголовками."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


TOKEN = re.compile(r"[а-я\u0451a-z]+|[0-9]+", re.IGNORECASE)
NAMES = ["rare_exact_query_match", "rare_prefix_query_match",
         "common_exact_query_match", "common_prefix_query_match"]


def _process(query: str, titles: list[str], output: np.ndarray) -> None:
    qwords = set(TOKEN.findall(query.lower().replace("\u0451", "е")))
    qprefix = {word[:5] for word in qwords}
    if not qwords:
        return
    title_words = [set(TOKEN.findall(title.lower().replace("\u0451", "е")))
                   for title in titles]
    exact_count = Counter(word for words in title_words for word in words if word in qwords)
    prefix_sets = [{word[:5] for word in words} for words in title_words]
    prefix_count = Counter(word for words in prefix_sets for word in words if word in qprefix)
    exact_weight = {word: 1.0 / (1.0 + exact_count[word]) for word in qwords}
    prefix_weight = {word: 1.0 / (1.0 + prefix_count[word]) for word in qprefix}
    exact_total = sum(exact_weight.values())
    prefix_total = sum(prefix_weight.values())
    for i, (words, prefixes) in enumerate(zip(title_words, prefix_sets)):
        exact_hit = words & qwords
        prefix_hit = prefixes & qprefix
        output[i, 0] = sum(exact_weight[word] for word in exact_hit) / exact_total
        output[i, 1] = sum(prefix_weight[word] for word in prefix_hit) / prefix_total
        output[i, 2] = len(exact_hit) / len(qwords)
        output[i, 3] = len(prefix_hit) / max(len(qprefix), 1)


def build_rare_query_match(source: Path, keys: pd.DataFrame,
                           cache: Path) -> pd.DataFrame:
    if cache.exists():
        saved = pd.read_pickle(cache)
        if len(saved) != len(keys):
            raise ValueError("Stale rare-query-match cache")
        return saved
    result = np.zeros((len(keys), len(NAMES)), dtype=np.float32)
    carry = None
    offset = 0
    for chunk in pd.read_csv(source, usecols=["query", "title"], dtype="string",
                             chunksize=100_000):
        chunk = chunk.fillna("")
        chunk["search_id"] = keys.search_id.iloc[offset:offset + len(chunk)].to_numpy()
        chunk["row"] = np.arange(offset, offset + len(chunk), dtype=np.int32)
        offset += len(chunk)
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        ids = chunk.search_id.to_numpy()
        starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        if len(starts) == 1:
            carry = chunk
            continue
        for start, end in zip(starts[:-1], starts[1:]):
            rows = chunk.iloc[start:end]
            block = np.zeros((len(rows), len(NAMES)), dtype=np.float32)
            _process(str(rows["query"].iloc[0]), rows.title.astype(str).to_list(), block)
            result[rows.row.to_numpy()] = block
        carry = chunk.iloc[starts[-1]:].copy()
        print(f"rare query match: {offset:,} rows", flush=True)
    if carry is not None and len(carry):
        block = np.zeros((len(carry), len(NAMES)), dtype=np.float32)
        _process(str(carry["query"].iloc[0]), carry.title.astype(str).to_list(), block)
        result[carry.row.to_numpy()] = block
    if offset != len(keys):
        raise ValueError("Source and keys have different row counts")
    features = pd.DataFrame(result, columns=NAMES)
    cache.parent.mkdir(parents=True, exist_ok=True)
    features.to_pickle(cache)
    return features
