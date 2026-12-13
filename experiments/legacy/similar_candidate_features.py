"""Модуль сравнивает заголовок объявления с похожими объявлениями выдачи."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


TOKEN = re.compile(r"[а-я\u0451a-z]+|[0-9]+", re.IGNORECASE)
NAMES = [
    "peer_title_similarity_max", "peer_title_similarity_mean",
    "peer_title_similarity_top_pctr", "peer_title_mean_price_gap",
    "peer_title_mean_pctr_gap", "peer_title_nearest_pctr_gap",
    "peer_title_nearest_price_gap", "peer_title_price_closeness",
    "peer_title_token_commonness", "peer_title_token_count",
    "price_vs_top_pctr_mean", "near_price_count", "near_pctr_count",
    "near_age_count", "nearest_age_gap", "same_title_count",
]


def _process(titles: list[str], price: np.ndarray, pctr: np.ndarray,
             age: np.ndarray, output: np.ndarray) -> None:
    n = len(titles)
    if n == 0:
        return
    sets = [{token[:6] for token in TOKEN.findall(title.lower().replace("\u0451", "е"))}
            for title in titles]
    counts = Counter(token for words in sets for token in words)
    vocabulary = {token: i for i, token in enumerate(counts)}
    matrix = np.zeros((n, len(vocabulary)), dtype=np.float32)
    for i, words in enumerate(sets):
        for token in words:
            matrix[i, vocabulary[token]] = 1.0
    matrix /= np.maximum(1.0, np.linalg.norm(matrix, axis=1, keepdims=True))
    similarity = matrix @ matrix.T
    np.fill_diagonal(similarity, 0.0)
    total = similarity.sum(axis=1)
    logprice = np.log1p(np.clip(price, 0, None))
    top = np.argsort(pctr)[-min(5, n):]
    output[:, 0] = similarity.max(axis=1)
    output[:, 1] = total / max(n - 1, 1)
    output[:, 2] = similarity[:, top].mean(axis=1)
    output[:, 3] = (similarity @ logprice) / (total + 1e-4) - logprice
    output[:, 4] = (similarity @ pctr) / (total + 1e-4) - pctr
    nearest = np.argmax(similarity, axis=1)
    output[:, 5] = pctr[nearest] - pctr
    output[:, 6] = logprice[nearest] - logprice
    price_distance = np.abs(logprice[:, None] - logprice[None, :])
    output[:, 7] = (similarity * np.exp(-price_distance)).max(axis=1)
    output[:, 8] = [np.mean([counts[token] / n for token in words]) if words else 0
                    for words in sets]
    output[:, 9] = [len(words) for words in sets]
    output[:, 10] = logprice - logprice[top].mean()
    output[:, 11] = (price_distance < 0.2).sum(axis=1) - 1
    output[:, 12] = (np.abs(pctr[:, None] - pctr[None, :]) < 0.003).sum(axis=1) - 1
    age_distance = np.abs(age[:, None] - age[None, :])
    output[:, 13] = (age_distance < 1).sum(axis=1) - 1
    age_distance[np.diag_indices(n)] = np.inf
    output[:, 14] = np.min(age_distance, axis=1) if n > 1 else np.nan
    title_counts = Counter(titles)
    output[:, 15] = [title_counts[title] for title in titles]


def build_similar_candidate_features(source: Path, keys: pd.DataFrame,
                                     base: pd.DataFrame, cache: Path) -> pd.DataFrame:
    if cache.exists():
        saved = pd.read_pickle(cache)
        if len(saved) != len(keys):
            raise ValueError("Stale similar-candidate cache")
        return saved
    result = np.zeros((len(keys), len(NAMES)), dtype=np.float32)
    prices = base.price.to_numpy(dtype=np.float32)
    pctrs = base.pctr.to_numpy(dtype=np.float32)
    ages = base.item_age_days.to_numpy(dtype=np.float32)
    carry = None
    offset = 0
    for chunk in pd.read_csv(source, usecols=["title"], dtype="string",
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
            idx = rows.row.to_numpy()
            block = np.zeros((len(rows), len(NAMES)), dtype=np.float32)
            _process(rows.title.astype(str).to_list(),
                     prices[idx], pctrs[idx], ages[idx], block)
            result[idx] = block
        carry = chunk.iloc[starts[-1]:].copy()
        print(f"similar candidates: {offset:,} rows", flush=True)
    if carry is not None and len(carry):
        idx = carry.row.to_numpy()
        block = np.zeros((len(carry), len(NAMES)), dtype=np.float32)
        _process(carry.title.astype(str).to_list(),
                 prices[idx], pctrs[idx], ages[idx], block)
        result[idx] = block
    if offset != len(keys):
        raise ValueError("Source and keys have different row counts")
    features = pd.DataFrame(result, columns=NAMES)
    cache.parent.mkdir(parents=True, exist_ok=True)
    features.to_pickle(cache)
    return features
