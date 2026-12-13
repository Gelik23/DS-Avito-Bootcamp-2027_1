"""Скрипт обучает ансамбль раннего этапа и сохраняет прогноз."""
from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from buyer_graph_future import future_pctr_delta
from pack_submission import align_predictions, pack_submission
from pctr_context import build_latest_pctr_delta, build_pctr_context, query_hashes
from pctr_context_fold_model import fold_context
from solution import load_features
from text_extra import build_text_features
from text_matching import build_bigram_coverage

THREADS = 8
CATEGORICAL = ["category", "location_id"]
CLASSIFIER_ROUNDS = {"weighted": 109, "unweighted": 161}
RANKER_ROUNDS = 93
GAIN_ROUNDS = 119
CATBOOST_ROUNDS = 350
CONTEXT_ROUNDS = 220


def percentile_within_search(values: np.ndarray, ids: pd.Series) -> np.ndarray:
    return pd.Series(values).groupby(ids.to_numpy(), sort=False).rank(pct=True).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("final_output"))
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()
    data, out = args.data_dir, args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    base, keys, y = load_features(data / "train.csv.gz", out / "train_features.pkl")
    test_base, test_keys, _ = load_features(data / "test.csv.gz", out / "test_features.pkl")
    if y is None or not np.isin(y, [0, 1, 3]).all():
        raise ValueError("Training targets must be 0, 1, or 3")
    for frame in (base, test_base):
        for column in CATEGORICAL:
            frame[column] = frame[column].fillna(-1).astype("int32").astype("category")
    train_extra = build_text_features(data / "train.csv.gz", out / "extra_text_train.pkl")
    test_extra = build_text_features(data / "test.csv.gz", out / "extra_text_test.pkl")
    if len(train_extra) != len(base) or len(test_extra) != len(test_base):
        raise ValueError("Text feature rows do not match base feature rows")
    x = pd.concat([base, train_extra], axis=1)
    test_x = pd.concat([test_base, test_extra], axis=1)
    params = {
        "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.045,
        "num_leaves": 31, "min_data_in_leaf": 300, "feature_fraction": 0.85,
        "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0,
        "verbosity": -1, "num_threads": args.threads, "seed": 42,
    }
    predictions: dict[str, np.ndarray] = {}
    for name, rounds in CLASSIFIER_ROUNDS.items():
        weights = np.where(y == 3, 3.0, 1.0) if name == "weighted" else None
        dataset = lgb.Dataset(x, label=(y > 0).astype("uint8"), weight=weights,
                              categorical_feature=CATEGORICAL)
        model = lgb.train(params, dataset, num_boost_round=rounds)
        model.save_model(str(out / f"{name}.txt"))
        predictions[name] = model.predict(test_x, num_threads=args.threads)
        print(f"trained {name}: {rounds} trees", flush=True)

    active = pd.Series(y).groupby(keys.search_id, sort=False).transform("max").gt(0).to_numpy()
    order = np.flatnonzero(active)
    ids = keys.search_id.to_numpy()
    order = order[np.argsort(ids[order], kind="stable")]
    groups = keys.iloc[order].groupby("search_id", sort=False).size().to_numpy()
    rank_data = lgb.Dataset(base.iloc[order], label=y[order].astype("int8"),
                            group=groups, categorical_feature=CATEGORICAL)
    rank_params = {
        "objective": "lambdarank", "metric": "ndcg", "eval_at": [10],
        "label_gain": [0, 1, 2, 3], "learning_rate": 0.045,
        "num_leaves": 31, "min_data_in_leaf": 150, "feature_fraction": 0.85,
        "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0,
        "lambdarank_truncation_level": 15, "verbosity": -1,
        "num_threads": args.threads, "seed": 42,
    }
    ranker = lgb.train(rank_params, rank_data, num_boost_round=RANKER_ROUNDS)
    ranker.save_model(str(out / "ranker.txt"))
    predictions["ranker"] = ranker.predict(test_base, num_threads=args.threads)
    print(f"trained ranker: {RANKER_ROUNDS} trees", flush=True)

    gain_params = {**params, "objective": "regression", "metric": "l2"}
    gain_data = lgb.Dataset(x, label=y.astype("float32"),
                            categorical_feature=CATEGORICAL)
    gain_model = lgb.train(gain_params, gain_data, num_boost_round=GAIN_ROUNDS)
    gain_model.save_model(str(out / "gain.txt"))
    predictions["gain"] = gain_model.predict(test_x, num_threads=args.threads)
    print(f"trained expected gain: {GAIN_ROUNDS} trees", flush=True)

    query_hash = query_hashes(data / "train.csv.gz", out / "train_query_hash.npy")
    train_context = fold_context(keys, base, query_hash, out / "train_context_fold3.pkl")
    test_context = build_pctr_context(data / "test.csv.gz", test_base, test_keys,
                                      out / "test_pctr_context.pkl")
    context_train = pd.concat([x, train_context], axis=1)
    context_test = pd.concat([test_x, test_context], axis=1)
    context_data = lgb.Dataset(context_train, label=(y > 0).astype("uint8"),
                               weight=np.where(y == 3, 3.0, 1.0),
                               categorical_feature=CATEGORICAL)
    context_model = lgb.train(params, context_data, num_boost_round=CONTEXT_ROUNDS)
    context_model.save_model(str(out / "context_model.txt"))
    context_rank = percentile_within_search(
        context_model.predict(context_test, num_threads=args.threads),
        test_keys.search_id,
    )
    print(f"trained density-matched context model: {CONTEXT_ROUNDS} trees", flush=True)

    ranks = {name: percentile_within_search(pred, test_keys.search_id)
             for name, pred in predictions.items()}
    score = (0.28125 * (ranks["weighted"] + ranks["unweighted"])
             + 0.1875 * ranks["ranker"] + 0.25 * ranks["gain"])

    for frame in (x, test_x):
        for column in CATEGORICAL:
            frame[column] = frame[column].astype("int32").astype(str)
    cat_model = CatBoostClassifier(
        iterations=CATBOOST_ROUNDS, depth=6, learning_rate=0.05,
        l2_leaf_reg=10, loss_function="Logloss", random_seed=42,
        thread_count=args.threads, verbose=100, allow_writing_files=False,
    )
    cat_model.fit(x, (y > 0).astype("uint8"),
                  sample_weight=np.where(y == 3, 3.0, 1.0),
                  cat_features=CATEGORICAL)
    cat_model.save_model(str(out / "catboost.cbm"))
    cat_score = percentile_within_search(
        cat_model.predict_proba(test_x, thread_count=args.threads)[:, 1],
        test_keys.search_id,
    )
    score = 0.5 * (score + cat_score)
    print(f"trained CatBoost: {CATBOOST_ROUNDS} trees", flush=True)

    item_history = pd.DataFrame({"item_id": keys.item_id,
                                 "clicked": (y > 0).astype("int8")})
    prior_clicks = item_history.groupby("item_id", sort=False).clicked.sum()
    score += 0.1 * np.log1p(test_keys.item_id.map(prior_clicks).fillna(0).to_numpy())
    bigram = build_bigram_coverage(data / "test.csv.gz", out / "test_bigram_coverage.npy")
    if len(bigram) != len(test_keys):
        raise ValueError("Bigram feature rows do not match test rows")
    score += 0.05 * percentile_within_search(bigram, test_keys.search_id)
    score += 0.1 * np.log1p(test_base["user_item_views_7d"].fillna(0).clip(lower=0).to_numpy())
    score += 0.1 * percentile_within_search(
        test_extra["stem_query_coverage"].to_numpy(), test_keys.search_id)
    latest = build_latest_pctr_delta(data / "test.csv.gz", test_base, test_keys,
                                     out / "test_pctr_latest_v2.pkl")
    score += 4.0 * latest.pctr_latest_rank_delta.to_numpy()
    score += 1.5 * latest.pctr_item_latest_rank_delta.to_numpy() * (
        latest.pctr_latest_rank_delta.to_numpy() == 0)
    score += 20.0 * future_pctr_delta(
        test_base, test_keys, out / "test_buyer_future_pctr.npy")
    score = 0.75 * score + 0.25 * context_rank
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite prediction")

    submission = test_keys[["search_id", "item_id"]].copy()
    submission["score"] = score
    sample = pd.read_csv(data / "sample_submission.csv",
                         usecols=["search_id", "item_id"],
                         dtype={"search_id": "string", "item_id": "string"},
                         keep_default_na=False)
    checked = align_predictions(sample, submission)
    checked.to_csv(out / "submission.csv", index=False)
    compact = pack_submission(checked)
    (out / "submission-top10.txt").write_text(compact, encoding="ascii")
    print(f"wrote {len(checked):,} unique, finite scores and packed top 10", flush=True)


if __name__ == "__main__":
    main()
