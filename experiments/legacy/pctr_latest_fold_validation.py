"""Скрипт проверяет последний pctr и его смесь с моделью."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pctr_context_fold_model import fold_context
from pctr_residual_experiment import ranks
from pctr_temporal_aggregation_experiment import aggregates
from solution import load_features, ndcg10
from text_extra import build_text_features


def latest_fold_delta(keys: pd.DataFrame, base: pd.DataFrame,
                      query_hash: np.ndarray, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_pickle(cache)
    fold = (pd.util.hash_pandas_object(keys.search_id, index=False)
            .to_numpy(dtype=np.uint64) % np.uint64(3)).astype(np.uint8)
    result = pd.DataFrame(index=keys.index,
                          columns=["latest_delta", "max_delta"], dtype=np.float32)
    for day in sorted(keys.day.unique()):
        for part in range(3):
            mask = keys.day.eq(day).to_numpy() & (fold == part)
            sk, sb = keys.loc[mask], base.loc[mask]
            variants = aggregates(sk, sb, query_hash[mask])
            raw_rank = ranks(sb.pctr.to_numpy(), sk.search_id)
            result.loc[mask, "latest_delta"] = ranks(variants["newest"], sk.search_id) - raw_rank
            result.loc[mask, "max_delta"] = ranks(variants["max"], sk.search_id) - raw_rank
            print(f"latest day {day}, fold {part}: {mask.sum():,} rows", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    result.to_pickle(cache)
    return result


def main() -> None:
    source = Path("/Users/angelinatitova/Downloads/train.csv.gz")
    out = Path("outputs/pctr_context")
    base, keys, y = load_features(source, Path("outputs/train_features.pkl"))
    assert y is not None
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    extra = build_text_features(source, Path("outputs/extra_text_train.pkl"))
    query_hash = np.load(out / "train_query_hash.npy")
    context = fold_context(keys, base, query_hash, out / "train_fold3.pkl")
    deltas = latest_fold_delta(keys, base, query_hash, out / "train_fold3_latest.pkl")
    extended = pd.concat([base, extra, context], axis=1)
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        incumbent = np.load(out / f"incumbent_day{day}.npy")
        model = lgb.Booster(model_file=str(out / f"context_fold_model_day{day}.txt"))
        pred = model.predict(extended.loc[valid], num_threads=8)
        model_rank = ranks(pred, vk.search_id)
        last = deltas.loc[valid, "latest_delta"].to_numpy()
        high = deltas.loc[valid, "max_delta"].to_numpy()
        row = {"baseline": ndcg10(vk, vy, incumbent)}
        for name, delta in {"latest": last, "max": high,
                            "latest70_max30": 0.7 * last + 0.3 * high}.items():
            for weight in (4.0, 6.0, 8.0):
                direct = incumbent + weight * delta
                row[f"{name}_{weight}"] = ndcg10(vk, vy, direct)
                if weight == 6.0:
                    for blend in (0.25, 0.5):
                        row[f"{name}_{weight}_blend_{blend}"] = ndcg10(
                            vk, vy, (1 - blend) * direct + blend * model_rank)
        results[str(day)] = row
        print(day, row, flush=True)
        (out / "latest_fold_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
