"""Модуль считает совпадения запроса и заголовка по словам и их порядку."""
from __future__ import annotations

import math
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


TOKEN = re.compile(r"\w+", re.UNICODE)
LATIN = re.compile(r"[a-z]", re.IGNORECASE)
FEATURES = (
    "tfidf_word_cosine", "tfidf_char_cosine", "query_bigram_coverage",
    "query_tokens_in_order", "query_last_token_match", "query_latin_coverage",
    "query_numeric_coverage", "query_latin_mismatch_count",
    "query_numeric_mismatch_count",
)


def tokenize(value: str) -> list[str]:
    return TOKEN.findall(value.lower())


def word_terms(words: list[str]) -> Counter[str]:
    terms = Counter("w:" + word for word in words)
    terms.update("b:" + left + " " + right for left, right in zip(words, words[1:]))
    return terms


def char_terms(words: list[str]) -> Counter[str]:
    terms: Counter[str] = Counter()
    for word in words:
        padded = " " + word + " "
        for size in (3, 4):
            terms.update(padded[i:i + size] for i in range(len(padded) - size + 1))
    return terms


def fit_idf(train_source: Path, cache: Path) -> tuple[dict[str, float], dict[str, float], float]:
    if cache.exists():
        with cache.open("rb") as file:
            return pickle.load(file)
    rng = np.random.default_rng(42)
    word_df: Counter[str] = Counter()
    char_df: Counter[str] = Counter()
    n = 0
    for chunk in pd.read_csv(train_source, usecols=["day", "title"],
                             dtype={"title": "string"}, chunksize=200_000):
        earlier = chunk.loc[chunk.day < 3, "title"]
        if earlier.empty:
            continue
        idx = rng.choice(len(earlier), size=min(8_000, len(earlier)), replace=False)
        for title in earlier.iloc[idx].fillna(""):
            words = tokenize(str(title))
            word_df.update(word_terms(words).keys())
            char_df.update(char_terms(words).keys())
            n += 1
        print(f"text IDF corpus: {n:,} titles", flush=True)
    word_idf = {term: math.log((n + 1) / (df + 1)) + 1 for term, df in word_df.items()}
    char_idf = {term: math.log((n + 1) / (df + 1)) + 1 for term, df in char_df.items()}
    unknown = math.log(n + 1) + 1
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as file:
        pickle.dump((word_idf, char_idf, unknown), file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"IDF vocabulary: {len(word_idf):,} words/bigrams, {len(char_idf):,} char ngrams", flush=True)
    return word_idf, char_idf, unknown


def weighted_vector(terms: Counter[str], idf: dict[str, float], unknown: float) -> tuple[dict[str, float], float]:
    vector = {term: (1 + math.log(count)) * idf.get(term, unknown) for term, count in terms.items()}
    norm = math.sqrt(sum(weight * weight for weight in vector.values()))
    return vector, norm


def cosine(left: dict[str, float], left_norm: float,
           right: dict[str, float], right_norm: float) -> float:
    if left_norm == 0 or right_norm == 0:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    return sum(weight * right.get(term, 0.0) for term, weight in left.items()) / (left_norm * right_norm)


def build_bigram_coverage(source: Path, cache: Path) -> np.ndarray:
    if cache.exists():
        return np.load(cache)
    blocks = []
    for chunk in pd.read_csv(source, usecols=["query", "title"], dtype="string",
                             chunksize=200_000):
        output = np.empty(len(chunk), dtype=np.float32)
        query_cache: dict[str, set[tuple[str, str]]] = {}
        for i, (query, title) in enumerate(zip(chunk["query"].fillna(""), chunk.title.fillna(""))):
            query, title = str(query).lower(), str(title).lower()
            pairs = query_cache.get(query)
            if pairs is None:
                qw = tokenize(query)
                pairs = set(zip(qw, qw[1:]))
                query_cache[query] = pairs
            tw = tokenize(title)
            output[i] = len(pairs & set(zip(tw, tw[1:]))) / max(len(pairs), 1)
        blocks.append(output)
        print(f"bigram coverage: {sum(len(block) for block in blocks):,} rows", flush=True)
    result = np.concatenate(blocks)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, result)
    return result


def build_features(source: Path, cache: Path, word_idf: dict[str, float],
                   char_idf: dict[str, float], unknown: float) -> pd.DataFrame:
    if cache.exists():
        return pd.read_pickle(cache)
    blocks = []
    for chunk in pd.read_csv(source, usecols=["query", "title"], dtype="string",
                             chunksize=100_000):
        out = {name: np.empty(len(chunk), dtype=np.float32) for name in FEATURES}
        query_cache: dict[str, tuple] = {}
        for i, (query, title) in enumerate(zip(chunk["query"].fillna(""), chunk.title.fillna(""))):
            query, title = str(query).lower(), str(title).lower()
            info = query_cache.get(query)
            if info is None:
                qw = tokenize(query)
                qb = set(zip(qw, qw[1:]))
                latin = {w for w in qw if LATIN.search(w)}
                numeric = {w for w in qw if any(c.isdigit() for c in w)}
                qwv, qwn = weighted_vector(word_terms(qw), word_idf, unknown)
                qcv, qcn = weighted_vector(char_terms(qw), char_idf, unknown)
                info = (qw, qb, latin, numeric, qwv, qwn, qcv, qcn)
                query_cache[query] = info
            qw, qb, latin, numeric, qwv, qwn, qcv, qcn = info
            tw = tokenize(title)
            ts = set(tw)
            tb = set(zip(tw, tw[1:]))
            twv, twn = weighted_vector(word_terms(tw), word_idf, unknown)
            tcv, tcn = weighted_vector(char_terms(tw), char_idf, unknown)
            out["tfidf_word_cosine"][i] = cosine(qwv, qwn, twv, twn)
            out["tfidf_char_cosine"][i] = cosine(qcv, qcn, tcv, tcn)
            out["query_bigram_coverage"][i] = len(qb & tb) / max(len(qb), 1)
            matched = iter(tw)
            out["query_tokens_in_order"][i] = float(bool(qw) and all(any(token == w for token in matched) for w in qw))
            out["query_last_token_match"][i] = float(bool(qw) and qw[-1] in ts)
            out["query_latin_coverage"][i] = len(latin & ts) / max(len(latin), 1)
            out["query_numeric_coverage"][i] = len(numeric & ts) / max(len(numeric), 1)
            out["query_latin_mismatch_count"][i] = len(latin - ts)
            out["query_numeric_mismatch_count"][i] = len(numeric - ts)
        blocks.append(pd.DataFrame(out, columns=FEATURES))
        print(f"text matching: {sum(len(block) for block in blocks):,} rows", flush=True)
    features = pd.concat(blocks, ignore_index=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    features.to_pickle(cache)
    return features
