"""Скрипт проверяет историю одинаковых заголовков и пар с запросом."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from buyer_feature_engineering import incumbent_with_bonuses
from pctr_residual_experiment import ranks
from solution import load_features, ndcg10
from text_extra import build_text_features
from text_matching import build_bigram_coverage


def read_text_keys(source: Path, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_pickle(cache)
    raw = pd.read_csv(source, usecols=["query", "title"], dtype="string")
    raw = raw.fillna("").apply(lambda col: col.str.lower().str.strip())
    result = pd.DataFrame({
        "title": pd.util.hash_pandas_object(raw["title"], index=False).to_numpy(),
        "query_title": pd.util.hash_pandas_object(raw, index=False).to_numpy(),
    })
    cache.parent.mkdir(parents=True, exist_ok=True)
    result.to_pickle(cache)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/title_history"))
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    source = args.data_dir / "train.csv.gz"
    base, keys, y = load_features(source, Path("outputs/train_features.pkl"))
    assert y is not None
    for col in ("category", "location_id"):
        base[col] = base[col].fillna(-1).astype("int32").astype("category")
    extra = build_text_features(source, Path("outputs/extra_text_train.pkl"))
    bigram = pd.DataFrame({"query_bigram_coverage": build_bigram_coverage(
        source, out / "train_bigram.npy")})
    hashes = read_text_keys(source, out / "text_hashes.pkl")
    x = pd.concat([base, extra], axis=1)
    results = {}
    for day in (3, 4):
        past = keys.day.lt(day).to_numpy()
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        current = incumbent_with_bonuses(base, x, keys, y, valid, day, bigram, extra)
        day_result = {"baseline": ndcg10(vk, vy, current), "signals": {}}
        for key_name in ("title", "query_title"):
            history = pd.DataFrame({
                "hash": hashes.loc[past, key_name].to_numpy(),
                "click": (y[past] > 0).astype("int8"),
                "gain": y[past].astype("int8"),
                "pctr": base.loc[past, "pctr"].to_numpy(),
            }).groupby("hash", sort=False).agg(
                n=("click", "size"), clicks=("click", "sum"),
                gain=("gain", "sum"), expected=("pctr", "sum"))
            lookup = hashes.loc[valid, key_name]
            n = lookup.map(history.n).fillna(0).to_numpy()
            clicks = lookup.map(history.clicks).fillna(0).to_numpy()
            gain = lookup.map(history.gain).fillna(0).to_numpy()
            expected = lookup.map(history.expected).fillna(0).to_numpy()
            calibration = (y[past] > 0).mean() / base.loc[past, "pctr"].mean()
            signals = {
                "frequency": np.log1p(n),
                "past_clicks": np.log1p(clicks),
                "smoothed_gain_rate": (gain + 20 * y[past].mean()) / (n + 20),
                "click_residual": (clicks - calibration * expected) / np.sqrt(n + 10),
            }
            for name, value in signals.items():
                signal_rank = ranks(value, vk.search_id)
                trial = {}
                for weight in (0.02, 0.05, 0.1):
                    trial[str(weight)] = ndcg10(vk, vy, current + weight * signal_rank)
                day_result["signals"][f"{key_name}_{name}"] = trial
            print(f"day {day}, {key_name}: seen {np.mean(n > 0):.3%}, "
                  f"clicked in past {np.mean(clicks > 0):.3%}", flush=True)
        results[str(day)] = day_result
        (out / "metrics.json").write_text(json.dumps(results, indent=2))
        print(f"day {day}: baseline {day_result['baseline']:.8f}; "
              f"best {max((v, k, w) for k, s in day_result['signals'].items() for w, v in s.items())}",
              flush=True)


if __name__ == "__main__":
    main()
