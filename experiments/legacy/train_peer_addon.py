"""Скрипт обучает модель похожих объявлений и сохраняет отдельный прогноз."""
from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pack_submission import align_predictions, pack_submission
from rare_query_match import build_rare_query_match
from similar_candidate_features import build_similar_candidate_features
from solution import load_features
from text_extra import build_text_features


def rank(values: np.ndarray, ids: pd.Series) -> np.ndarray:
    return pd.Series(values).groupby(ids.to_numpy(), sort=False).rank(pct=True).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("final_output"))
    parser.add_argument("--output-dir", type=Path, default=Path("final_output_v15"))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data, cache = args.data_dir, args.cache_dir

    base, keys, y = load_features(data / "train.csv.gz", cache / "train_features.pkl")
    test_base, test_keys, _ = load_features(data / "test.csv.gz", cache / "test_features.pkl")
    if y is None:
        raise ValueError("Training labels missing")
    for frame in (base, test_base):
        for column in ("category", "location_id"):
            frame[column] = frame[column].fillna(-1).astype("int32").astype("category")

    train_extra = build_text_features(data / "train.csv.gz", cache / "extra_text_train.pkl")
    test_extra = build_text_features(data / "test.csv.gz", cache / "extra_text_test.pkl")
    train_rare = build_rare_query_match(data / "train.csv.gz", keys,
                                         cache / "rare_query_match_train.pkl")
    test_rare = build_rare_query_match(data / "test.csv.gz", test_keys,
                                        cache / "rare_query_match_test.pkl")
    train_peer = build_similar_candidate_features(
        data / "train.csv.gz", keys, base, cache / "similar_candidate_train.pkl")
    test_peer = build_similar_candidate_features(
        data / "test.csv.gz", test_keys, test_base, cache / "similar_candidate_test.pkl")
    x = pd.concat([base, train_extra, train_rare, train_peer], axis=1)
    test_x = pd.concat([test_base, test_extra, test_rare, test_peer], axis=1)
    if list(x.columns) != list(test_x.columns):
        raise ValueError("Train and test feature columns differ")
    dataset = lgb.Dataset(x, label=(y > 0).astype("uint8"),
                          weight=np.where(y == 3, 3.0, 1.0),
                          categorical_feature=["category", "location_id"])
    model = lgb.train({"objective": "binary", "metric": "None", "learning_rate": 0.045,
                       "num_leaves": 31, "min_data_in_leaf": 300,
                       "feature_fraction": 0.85, "bagging_fraction": 0.85,
                       "bagging_freq": 1, "lambda_l2": 10.0,
                       "num_threads": args.threads, "verbosity": -1, "seed": 42},
                      dataset, num_boost_round=250)
    model.save_model(str(args.output_dir / "peer_model.txt"))
    peer_rank = rank(model.predict(test_x, num_threads=args.threads), test_keys.search_id)
    rare_rank = rank(test_rare.rare_exact_query_match.to_numpy(), test_keys.search_id)
    del x, test_x, dataset, model, base, test_base, train_extra, test_extra

    baseline = pd.read_csv(args.baseline_dir / "submission.csv",
                           dtype={"search_id": "string", "item_id": "string"},
                           keep_default_na=False)
    aligned = align_predictions(test_keys[["search_id", "item_id"]], baseline)
    score = aligned.score.to_numpy(dtype=np.float64) + 0.1 * peer_rank + 0.03 * rare_rank
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite prediction")
    prediction = test_keys[["search_id", "item_id"]].copy()
    prediction["score"] = score
    sample = pd.read_csv(data / "sample_submission.csv",
                         usecols=["search_id", "item_id"],
                         dtype={"search_id": "string", "item_id": "string"},
                         keep_default_na=False)
    checked = align_predictions(sample, prediction)
    checked.to_csv(args.output_dir / "submission.csv", index=False)
    compact = pack_submission(checked)
    (args.output_dir / "submission-top10.txt").write_text(compact, encoding="ascii")
    print(f"wrote {len(checked):,} finite scores, {len(compact):,} packed bytes", flush=True)


if __name__ == "__main__":
    main()
