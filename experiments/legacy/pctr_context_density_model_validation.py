"""Скрипт проверяет модель с историей pctr на выборке размера теста."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pctr_residual_experiment import ranks
from solution import load_features, ndcg10
from text_extra import build_text_features


def subset_context(keys: pd.DataFrame, base: pd.DataFrame,
                   query_hash: np.ndarray) -> pd.DataFrame:
    ids = keys.search_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(ids)])
    groups = pd.DataFrame({
        "query": query_hash[starts],
        "location": base.location_id.astype("int32").to_numpy()[starts],
        "category": base.category.astype("int32").to_numpy()[starts],
    })
    group_id, _ = pd.factorize(pd.MultiIndex.from_frame(groups), sort=False)
    raw = base.pctr.to_numpy(dtype=np.float32)
    frame = pd.DataFrame({
        "group": np.repeat(group_id, sizes),
        "item": keys.item_id.to_numpy(),
        "pctr": raw,
    })
    grouped = frame.groupby(["group", "item"], sort=False).pctr
    mean = grouped.transform("mean").to_numpy(dtype=np.float32)
    count = grouped.transform("size").to_numpy(dtype=np.float32)
    return pd.DataFrame({
        "pctr_peer_mean": mean,
        "pctr_peer_count": count,
        "pctr_peer_minus_raw": mean - raw,
        "pctr_peer_rank_delta": ranks(mean, keys.search_id) - ranks(raw, keys.search_id),
    }, index=keys.index)


def main() -> None:
    source = Path("/Users/angelinatitova/Downloads/train.csv.gz")
    base, keys, y = load_features(source, Path("outputs/train_features.pkl"))
    assert y is not None
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    extra = build_text_features(source, Path("outputs/extra_text_train.pkl"))
    x = pd.concat([base, extra], axis=1)
    query_hash = np.load("outputs/pctr_context/train_query_hash.npy")
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        incumbent = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        model = lgb.Booster(model_file=f"outputs/pctr_context/context_model_day{day}.txt")
        day_results = []
        unique_ids = vk.search_id.drop_duplicates().to_numpy()
        for seed in (17, 29, 41):
            rng = np.random.default_rng(seed)
            chosen = set(rng.choice(unique_ids, size=len(unique_ids) // 3,
                                    replace=False))
            take = vk.search_id.isin(chosen).to_numpy()
            sk, sy, sb = vk.loc[take], vy[take], base.loc[valid].loc[take]
            ctx = subset_context(sk, sb, query_hash[valid][take])
            extended = pd.concat([x.loc[valid].loc[take], ctx], axis=1)
            pred = model.predict(extended, num_threads=8)
            baseline = incumbent[take]
            direct = baseline + 6 * ctx.pctr_peer_rank_delta.to_numpy()
            model_rank = ranks(pred, sk.search_id)
            entry = {
                "seed": seed,
                "rows": int(take.sum()),
                "peer_coverage": float(ctx.pctr_peer_count.gt(1).mean()),
                "baseline": ndcg10(sk, sy, baseline),
                "direct": ndcg10(sk, sy, direct),
                "model": ndcg10(sk, sy, pred),
                "blend_25": ndcg10(sk, sy, 0.75 * direct + 0.25 * model_rank),
                "blend_50": ndcg10(sk, sy, 0.50 * direct + 0.50 * model_rank),
                "blend_75": ndcg10(sk, sy, 0.25 * direct + 0.75 * model_rank),
            }
            print(day, entry, flush=True)
            day_results.append(entry)
        results[str(day)] = day_results
        Path("outputs/pctr_context/density_model_metrics.json").write_text(
            json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
