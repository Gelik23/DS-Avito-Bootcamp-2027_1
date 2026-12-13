"""Скрипт проверяет формы слов, опечатки и транслитерацию."""
from __future__ import annotations

import argparse
import json
import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from pctr_residual_experiment import incumbent, ranks
from solution import load_features, ndcg10
from text_bonus_validation import per_search_ndcg

TOKEN = re.compile(r"[\w]+", re.UNICODE)
CYRILLIC = re.compile(r"[а-я\u0451]", re.IGNORECASE)
LATIN = re.compile(r"[a-z]", re.IGNORECASE)
SUFFIXES = tuple(sorted((
    "иями", "ями", "ами", "ией", "ого", "ему", "ыми", "ими", "овать",
    "овать", "евать", "ение", "ений", "ий", "ый", "ой", "ая", "яя",
    "ые", "ие", "ых", "их", "ую", "юю", "ого", "ему", "ом", "ем",
    "ам", "ям", "ах", "ях", "ов", "ев", "ей", "ия", "ья", "ие",
    "ье", "ию", "ью", "иям", "ием", "ия", "ей", "ам", "ям", "ы",
    "и", "а", "я", "у", "ю", "е", "о",
), key=len, reverse=True))
TRANSLIT = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e",
    "\u0451": "e", "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k",
    "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "ts",
    "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "", "ы": "y",
    "ь": "", "э": "e", "ю": "yu", "я": "ya",
})
NAMES = ("soft_token_coverage", "morph_token_coverage", "translit_token_coverage")


@lru_cache(maxsize=200_000)
def stem(token: str) -> str:
    if len(token) < 5 or not CYRILLIC.search(token):
        return token
    for ending in SUFFIXES:
        if token.endswith(ending) and len(token) - len(ending) >= 4:
            return token[:-len(ending)]
    return token


@lru_cache(maxsize=200_000)
def pair_similarity(a: str, b: str) -> tuple[float, bool, bool]:
    if a == b:
        return 1.0, False, False
    if any(c.isdigit() for c in a + b):
        return 0.0, False, False
    a_cyr, b_cyr = bool(CYRILLIC.search(a)), bool(CYRILLIC.search(b))
    a_lat, b_lat = bool(LATIN.search(a)), bool(LATIN.search(b))
    if a_cyr and b_cyr:
        if stem(a) == stem(b) and len(stem(a)) >= 4:
            return 0.95, True, False
        if min(len(a), len(b)) < 5 or a[:3] != b[:3] or abs(len(a) - len(b)) > 3:
            return 0.0, False, False
        ratio = SequenceMatcher(None, a, b).ratio()
        if ratio >= 0.80:
            return 0.75 * ratio, False, False
    elif a_lat and b_lat:
        if min(len(a), len(b)) < 5 or a[:3] != b[:3] or abs(len(a) - len(b)) > 2:
            return 0.0, False, False
        ratio = SequenceMatcher(None, a, b).ratio()
        if ratio >= 0.83:
            return 0.75 * ratio, False, False
    elif (a_cyr and b_lat) or (a_lat and b_cyr):
        if min(len(a), len(b)) < 4:
            return 0.0, False, False
        left, right = a.translate(TRANSLIT), b.translate(TRANSLIT)
        if left[:2] != right[:2] or abs(len(left) - len(right)) > 3:
            return 0.0, False, False
        ratio = SequenceMatcher(None, left, right).ratio()
        if ratio >= 0.77:
            return 0.85 * ratio, False, True
    return 0.0, False, False


def one_pair(query: str, title: str) -> tuple[float, float, float]:
    qw = TOKEN.findall(query.lower().replace("\u0451", "е"))
    tw = set(TOKEN.findall(title.lower().replace("\u0451", "е")))
    if not qw or not tw:
        return 0.0, 0.0, 0.0
    best = [max((pair_similarity(q, t) for t in tw),
                key=lambda result: result[0]) for q in dict.fromkeys(qw)]
    return (sum(value[0] for value in best) / len(best),
            sum(value[1] for value in best) / len(best),
            sum(value[2] for value in best) / len(best))


def build_features(source: Path, cache: Path, min_day: int = 3) -> pd.DataFrame:
    if cache.exists():
        return pd.read_pickle(cache)
    chunks = []
    done = 0
    for chunk in pd.read_csv(source, usecols=["day", "query", "title"],
                             dtype={"query": "string", "title": "string"},
                             chunksize=100_000):
        arr = np.zeros((len(chunk), len(NAMES)), dtype=np.float32)
        selected = np.flatnonzero(chunk.day.to_numpy() >= min_day)
        queries = chunk["query"].fillna("").to_numpy()
        titles = chunk["title"].fillna("").to_numpy()
        for i in selected:
            arr[i] = one_pair(str(queries[i]), str(titles[i]))
        chunks.append(pd.DataFrame(arr, columns=NAMES))
        done += len(chunk)
        print(f"semantic features: {done:,} rows", flush=True)
    frame = pd.concat(chunks, ignore_index=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(cache)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    base, keys, y = load_features(args.data_dir / "train.csv.gz",
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    matching = pd.read_pickle("outputs/text_matching/train_features.pkl")
    semantic = build_features(args.data_dir / "train.csv.gz",
                              Path("outputs/semantic_matching/train_features.pkl"))
    if len(semantic) != len(base):
        raise ValueError("Semantic feature rows do not match training rows")
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra], axis=1)
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        current = incumbent(base, x, keys, y, valid, day)
        current += 0.05 * ranks(matching.loc[valid, "query_bigram_coverage"].to_numpy(), vk.search_id)
        current += 0.1 * np.log1p(base.loc[valid, "user_item_views_7d"].fillna(0).clip(lower=0).to_numpy())
        baseline = ndcg10(vk, vy, current)
        day_result = {"baseline": baseline, "features": {}}
        for name in NAMES:
            rank = ranks(semantic.loc[valid, name].to_numpy(), vk.search_id)
            trials = {str(weight): ndcg10(vk, vy, current + weight * rank)
                      for weight in (0.025, 0.05, 0.1, 0.2)}
            day_result["features"][name] = trials
            print(f"day {day}, {name}: {trials}", flush=True)
        exact = ranks(base.loc[valid, "query_coverage"].to_numpy(), vk.search_id)
        morph = ranks(extra.loc[valid, "stem_query_coverage"].to_numpy(), vk.search_id)
        soft = ranks(semantic.loc[valid, "soft_token_coverage"].to_numpy(), vk.search_id)
        ablation = {}
        before = per_search_ndcg(vk, vy, current)
        for name, adjusted in {
            "exact_0.1": current + 0.1 * exact,
            "prefix4_0.1": current + 0.1 * morph,
            "soft_0.1": current + 0.1 * soft,
            "soft_0.125": current + 0.125 * soft,
            "soft_0.15": current + 0.15 * soft,
            "exact_0.05_soft_0.05": current + 0.05 * (exact + soft),
            "soft_0.1_plus_translit_0.1": current + 0.1 * (
                soft + ranks(semantic.loc[valid, "translit_token_coverage"].to_numpy(), vk.search_id)),
        }.items():
            after = per_search_ndcg(vk, vy, adjusted)
            delta = after - before
            ablation[name] = {"ndcg": float(after.mean()),
                              "uplift": float(delta.mean()),
                              "paired_se": float(delta.std(ddof=1) / np.sqrt(len(delta)))}
        day_result["ablation"] = ablation
        print(f"day {day} ablation: {ablation}", flush=True)
        results[str(day)] = day_result
        print(f"day {day} baseline: {baseline:.8f}", flush=True)
    pctr_control = {}
    for day in range(5):
        mask = keys.day.eq(day).to_numpy()
        day_keys, day_y = keys.loc[mask], y[mask]
        prior = base.loc[mask, "pctr"].to_numpy()
        prefix_rank = ranks(extra.loc[mask, "stem_query_coverage"].to_numpy(), day_keys.search_id)
        old = ndcg10(day_keys, day_y, prior)
        new = ndcg10(day_keys, day_y, prior + 0.1 * prefix_rank)
        pctr_control[str(day)] = {"pctr": old, "with_prefix_bonus": new,
                                  "uplift": new - old}
    results["pctr_prefix_control"] = pctr_control
    print(f"pctr prefix control: {pctr_control}", flush=True)
    output = Path("outputs/semantic_matching/metrics.json")
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
