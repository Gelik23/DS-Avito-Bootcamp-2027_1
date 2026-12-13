"""Модуль оценивает обычную цену, pctr и возраст по заголовку."""
from __future__ import annotations

from pathlib import Path
from array import array
import math
import re
import zlib

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr


TOKEN = re.compile(r"\w+", re.UNICODE)
DIMENSION = 2**18


def title_matrix(title: pd.Series, category: pd.Series) -> csr_matrix:
    indptr = array("i", [0])
    indices = array("i")
    data = array("f")
    for i, (name, cat) in enumerate(zip(title, category)):
        words = TOKEN.findall(name)
        terms = {"c:" + str(cat)}
        terms.update("w:" + word for word in words)
        terms.update("b:" + left + ":" + right
                     for left, right in zip(words, words[1:]))
        row = sorted({zlib.crc32(term.encode("utf-8")) % DIMENSION for term in terms})
        indices.extend(row)
        data.extend([1.0 / math.sqrt(len(row))] * len(row))
        indptr.append(len(indices))
        if (i + 1) % 500_000 == 0:
            print(f"title hashed {i + 1:,}", flush=True)
    result = csr_matrix((np.frombuffer(data, dtype=np.float32),
                         np.frombuffer(indices, dtype=np.int32),
                         np.frombuffer(indptr, dtype=np.int32)),
                        shape=(len(title), DIMENSION))
    return result


def item_catalog(train_source: Path, test_source: Path) -> pd.DataFrame:
    blocks = []
    columns = ["item_id", "title", "category", "price", "pctr", "item_age_days"]
    for source in (train_source, test_source):
        for chunk in pd.read_csv(source, usecols=columns,
                                 dtype={"item_id": "string", "title": "string"},
                                 chunksize=200_000):
            blocks.append(chunk)
            print(f"catalog read {source.name}: {sum(map(len, blocks)):,}", flush=True)
    raw = pd.concat(blocks, ignore_index=True)
    del blocks
    raw["title"] = raw.title.fillna("").str.lower().str.replace("\u0451", "е")
    raw["price"] = pd.to_numeric(raw.price, errors="coerce").clip(lower=0)
    raw["pctr"] = pd.to_numeric(raw.pctr, errors="coerce").clip(0, 1)
    raw["item_age_days"] = pd.to_numeric(raw.item_age_days, errors="coerce").clip(lower=0)
    item = raw.drop_duplicates("item_id", keep="first")[["item_id", "title", "category", "price", "item_age_days"]].copy()
    item["mean_pctr"] = item.item_id.map(raw.groupby("item_id", sort=False).pctr.mean())
    item.reset_index(drop=True, inplace=True)
    print(f"catalog unique items: {len(item):,}", flush=True)
    return item


def build_market_features(train_source: Path, test_source: Path,
                          train_keys: pd.DataFrame, test_keys: pd.DataFrame,
                          cache_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_cache = cache_dir / "title_market_train.pkl"
    test_cache = cache_dir / "title_market_test.pkl"
    if train_cache.exists() and test_cache.exists():
        return pd.read_pickle(train_cache), pd.read_pickle(test_cache)
    item = item_catalog(train_source, test_source)
    matrix = title_matrix(item.title, item.category.fillna(-1).astype("int32"))
    targets = np.column_stack([
        np.log1p(item.price.fillna(item.price.median()).to_numpy(dtype=np.float32)),
        item.mean_pctr.fillna(item.mean_pctr.median()).to_numpy(dtype=np.float32),
        np.log1p(item.item_age_days.fillna(item.item_age_days.median()).to_numpy(dtype=np.float32)),
    ])
    fold = (pd.util.hash_pandas_object(item.item_id, index=False)
            .to_numpy(dtype=np.uint64) % np.uint64(2)).astype(bool)
    predicted = np.empty_like(targets)
    for part in (False, True):
        fit = fold != part
        fit_matrix = matrix[fit]
        for column in range(targets.shape[1]):
            intercept = float(np.mean(targets[fit, column]))
            weights = lsqr(fit_matrix, targets[fit, column] - intercept,
                           damp=math.sqrt(20.0), atol=0.005, btol=0.005,
                           iter_lim=30)[0]
            predicted[~fit, column] = matrix[~fit] @ weights + intercept
        print(f"title ridge fold {int(part)}: {fit.sum():,} fit items", flush=True)
    item_features = pd.DataFrame({
        "item_id": item.item_id,
        "title_expected_log_price": predicted[:, 0],
        "title_expected_pctr": predicted[:, 1],
        "title_expected_log_age": predicted[:, 2],
    }).set_index("item_id")
    del matrix, item, targets, predicted
    out = []
    for keys, cache in ((train_keys, train_cache), (test_keys, test_cache)):
        features = item_features.reindex(keys.item_id.to_numpy()).reset_index(drop=True)
        if features.isna().any().any():
            raise ValueError("An item is missing from the title catalog")
        features = features.astype("float32")
        cache.parent.mkdir(parents=True, exist_ok=True)
        features.to_pickle(cache)
        out.append(features)
    return out[0], out[1]
