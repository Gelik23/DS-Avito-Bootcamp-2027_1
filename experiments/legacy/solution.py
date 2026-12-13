"""Скрипт проверяет ранний вариант ранжирования и формирует прогноз."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from text_extra import build_text_features

DATA_COLUMNS = [
    "search_id", "item_id", "day", "pctr", "price", "item_age_days",
    "category", "location_id", "query", "title", "user_known",
    "user_history_present", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_item_hours_since_view",
    "user_logcat_view_share_7d", "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
]
NUMERIC = DATA_COLUMNS[2:8] + DATA_COLUMNS[10:]
TOKEN = re.compile(r"[\w]+", flags=re.UNICODE)


def text_features(query: pd.Series, title: pd.Series) -> dict[str, np.ndarray]:
    n = len(query)
    out = {k: np.empty(n, dtype=np.float32) for k in (
        "query_len", "title_len", "query_words", "title_words", "word_overlap",
        "query_coverage", "title_coverage", "query_in_title", "first_word_match",
        "number_match", "title_has_hidden",
    )}
    cache: dict[str, tuple[set[str], set[str], int]] = {}
    for i, (q, t) in enumerate(zip(query.fillna(""), title.fillna(""))):
        q = q.lower()
        t = t.lower()
        info = cache.get(q)
        if info is None:
            words = set(TOKEN.findall(q))
            info = (words, {w for w in words if any(c.isdigit() for c in w)}, len(TOKEN.findall(q)))
            cache[q] = info
        qw, qnums, nq = info
        tw = set(TOKEN.findall(t))
        intersect = len(qw & tw)
        out["query_len"][i] = len(q)
        out["title_len"][i] = len(t)
        out["query_words"][i] = nq
        out["title_words"][i] = len(tw)
        out["word_overlap"][i] = intersect
        out["query_coverage"][i] = intersect / max(len(qw), 1)
        out["title_coverage"][i] = intersect / max(len(tw), 1)
        out["query_in_title"][i] = float(bool(q) and q in t)
        out["first_word_match"][i] = float(bool(qw) and q.split()[0] in tw)
        out["number_match"][i] = float(bool(qnums) and bool(qnums & tw))
        out["title_has_hidden"][i] = float("[скрыто]" in t)
    return out


def load_features(path: Path, cache: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None]:
    if cache is not None and cache.exists():
        saved = pd.read_pickle(cache)
        labels = saved.pop("target").to_numpy() if "target" in saved else None
        keys = saved[["search_id", "item_id", "day"]].copy()
        return saved.drop(columns=["search_id", "item_id"]), keys, labels
    blocks = []
    for chunk in pd.read_csv(path, chunksize=200_000, dtype={"search_id": "string", "item_id": "string", "query": "string", "title": "string"}):
        block = chunk.drop(columns=["query", "title"]).copy()
        for name, value in text_features(chunk["query"], chunk["title"]).items():
            block[name] = value
        for col in NUMERIC:
            block[col] = pd.to_numeric(block[col], downcast="float")
        blocks.append(block)
        print(f"features: {sum(len(b) for b in blocks):,} rows", flush=True)
    data = pd.concat(blocks, ignore_index=True)
    del blocks
    g = data.groupby("search_id", sort=False)
    data["search_size"] = g["pctr"].transform("size").astype("float32")
    for col in ("pctr", "price", "item_age_days"):
        median = g[col].transform("median").astype("float32")
        maximum = g[col].transform("max").astype("float32")
        data[f"{col}_group_median"] = median
        data[f"{col}_group_max"] = maximum
        data[f"{col}_over_median"] = (data[col] / median.clip(lower=1e-6)).astype("float32")
        data[f"{col}_rank_pct"] = g[col].rank(pct=True).astype("float32")
    data["log_price"] = np.log1p(data["price"].clip(lower=0)).astype("float32")
    data["log_age"] = np.log1p(data["item_age_days"].clip(lower=0)).astype("float32")
    data["log_views"] = np.log1p(data["user_views_7d"].clip(lower=0)).astype("float32")
    data["log_item_views"] = np.log1p(data["user_item_views_7d"].clip(lower=0)).astype("float32")
    data["log_logcat_views"] = np.log1p(data["user_logcat_views_7d"].clip(lower=0)).astype("float32")
    if cache is not None:
        data.to_pickle(cache)
    labels = data.pop("target").to_numpy() if "target" in data else None
    keys = data[["search_id", "item_id", "day"]].copy()
    return data.drop(columns=["search_id", "item_id"]), keys, labels


def ndcg10(keys: pd.DataFrame, target: np.ndarray, score: np.ndarray) -> float:
    search, _ = pd.factorize(keys["search_id"], sort=True)
    item = keys["item_id"].to_numpy()
    sizes = np.bincount(search)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    rank = np.lexsort((item, -np.asarray(score), search))
    ideal = np.lexsort((-target, search))
    top_rank = rank[(np.arange(len(rank)) - np.repeat(starts, sizes)) < 10]
    top_ideal = ideal[(np.arange(len(ideal)) - np.repeat(starts, sizes)) < 10]
    positions = np.arange(len(rank)) - np.repeat(starts, sizes)
    weights = (1 / np.log2(positions[positions < 10] + 2)).astype("float32")
    search_top = np.repeat(np.arange(len(sizes)), np.minimum(sizes, 10))
    actual = np.bincount(search_top, weights=target[top_rank] * weights, minlength=len(sizes))
    best = np.bincount(search_top, weights=target[top_ideal] * weights, minlength=len(sizes))
    return float(np.mean(actual[best > 0] / best[best > 0]))


def train(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    base_features, keys, y = load_features(data_dir / "train.csv.gz", out / "train_features.pkl")
    categorical = ["category", "location_id"]
    for c in categorical:
        base_features[c] = base_features[c].fillna(-1).astype("int32").astype("category")
    if args.no_extra_text:
        features = base_features
    else:
        extra = build_text_features(data_dir / "train.csv.gz", out / "extra_text_train.pkl")
        if len(extra) != len(base_features):
            raise ValueError("Extra text feature rows do not match training rows")
        features = pd.concat([base_features, extra], axis=1)
    train_mask = (keys.day < args.validation_day).to_numpy()
    valid_mask = (keys.day == args.validation_day).to_numpy()
    train_x = features.loc[train_mask]
    valid_x = features.loc[valid_mask]
    train_y = y[train_mask]
    valid_y = y[valid_mask]
    valid_keys = keys.loc[valid_mask]
    baseline = ndcg10(valid_keys, valid_y, valid_x.pctr.to_numpy())
    print(f"day {args.validation_day} pctr NDCG@10: {baseline:.6f}", flush=True)
    dataset = lgb.Dataset(train_x, label=(train_y > 0).astype("uint8"), weight=np.where(train_y == 3, 3.0, 1.0), categorical_feature=categorical, free_raw_data=False)
    valid_dataset = lgb.Dataset(valid_x, label=(valid_y > 0).astype("uint8"), weight=np.where(valid_y == 3, 3.0, 1.0), reference=dataset, categorical_feature=categorical, free_raw_data=False)
    params = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.045, "num_leaves": 31, "max_depth": -1, "min_data_in_leaf": 300, "feature_fraction": 0.85, "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0, "verbosity": -1, "num_threads": args.threads, "seed": 42}
    model = lgb.train(params, dataset, num_boost_round=args.rounds, valid_sets=[valid_dataset], callbacks=[lgb.early_stopping(80, verbose=True), lgb.log_evaluation(100)])
    prediction = model.predict(valid_x, num_threads=args.threads)
    model_score = ndcg10(valid_keys, valid_y, prediction)
    blend_score = ndcg10(valid_keys, valid_y, 0.8 * prediction + 0.2 * valid_x.pctr.to_numpy())
    print(f"day {args.validation_day} model NDCG@10: {model_score:.6f}; blend: {blend_score:.6f}", flush=True)
    model.save_model(str(out / "model_valid.txt"))
    metrics = {"pctr": baseline, "model": model_score, "blend": blend_score, "best_iteration": model.best_iteration}
    active = pd.Series(y).groupby(keys.search_id, sort=False).transform("max").gt(0).to_numpy()
    rank_train = train_mask & active
    rank_valid = valid_mask & active
    rank_valid_keys = keys.loc[rank_valid]
    search_ids = keys.search_id.to_numpy()
    rank_train_idx = np.flatnonzero(rank_train)
    rank_train_idx = rank_train_idx[np.argsort(search_ids[rank_train_idx], kind="stable")]
    rank_valid_idx = np.flatnonzero(rank_valid)
    rank_valid_idx = rank_valid_idx[np.argsort(search_ids[rank_valid_idx], kind="stable")]
    rank_train_groups = keys.iloc[rank_train_idx].groupby("search_id", sort=False).size().to_numpy()
    rank_valid_groups = keys.iloc[rank_valid_idx].groupby("search_id", sort=False).size().to_numpy()
    rank_data = lgb.Dataset(base_features.iloc[rank_train_idx], label=y[rank_train_idx].astype("int8"), group=rank_train_groups, categorical_feature=categorical)
    rank_eval = lgb.Dataset(base_features.iloc[rank_valid_idx], label=y[rank_valid_idx].astype("int8"), group=rank_valid_groups, reference=rank_data, categorical_feature=categorical)
    rank_params = {"objective": "lambdarank", "metric": "ndcg", "eval_at": [10], "label_gain": [0, 1, 2, 3], "learning_rate": 0.045, "num_leaves": 31, "min_data_in_leaf": 150, "feature_fraction": 0.85, "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0, "lambdarank_truncation_level": 15, "verbosity": -1, "num_threads": args.threads, "seed": 42}
    rank_model = lgb.train(rank_params, rank_data, num_boost_round=args.rounds, valid_sets=[rank_eval], callbacks=[lgb.early_stopping(80, verbose=True), lgb.log_evaluation(100)])
    rank_model.save_model(str(out / "ranker_valid.txt"))
    rank_pred = rank_model.predict(base_features.loc[rank_valid], num_threads=args.threads)
    click_pred = prediction[active[valid_mask]]
    grp = rank_valid_keys.search_id.to_numpy()
    rank_pct = pd.Series(rank_pred).groupby(grp).rank(pct=True).to_numpy()
    click_pct = pd.Series(click_pred).groupby(grp).rank(pct=True).to_numpy()
    mix_scores = {}
    for weight in (0.25, 0.5, 0.75):
        mix_scores[str(weight)] = ndcg10(rank_valid_keys, y[rank_valid], weight * rank_pct + (1 - weight) * click_pct)
    best_mix_weight = max(mix_scores, key=mix_scores.get)
    metrics.update({"ranker": ndcg10(rank_valid_keys, y[rank_valid], rank_pred), "ranker_best_iteration": rank_model.best_iteration, "rank_mix": mix_scores, "best_mix_weight": best_mix_weight})
    print(f"day {args.validation_day} rank mixtures: {mix_scores}", flush=True)
    unweighted_data = lgb.Dataset(train_x, label=(train_y > 0).astype("uint8"), categorical_feature=categorical)
    unweighted_eval = lgb.Dataset(valid_x, label=(valid_y > 0).astype("uint8"), reference=unweighted_data, categorical_feature=categorical)
    unweighted_model = lgb.train(params, unweighted_data, num_boost_round=args.rounds, valid_sets=[unweighted_eval], callbacks=[lgb.early_stopping(80, verbose=True), lgb.log_evaluation(100)])
    unweighted_model.save_model(str(out / "unweighted_valid.txt"))
    unweighted_pred = unweighted_model.predict(features.loc[rank_valid], num_threads=args.threads)
    unweighted_pct = pd.Series(unweighted_pred).groupby(grp).rank(pct=True).to_numpy()
    three_way_score = ndcg10(rank_valid_keys, y[rank_valid], 0.375 * (unweighted_pct + click_pct) + 0.25 * rank_pct)
    metrics.update({"unweighted": ndcg10(valid_keys, valid_y, unweighted_model.predict(valid_x, num_threads=args.threads)), "unweighted_best_iteration": unweighted_model.best_iteration, "three_way": three_way_score})
    print(f"day {args.validation_day} three-way NDCG@10: {three_way_score:.6f}", flush=True)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("feature importance", sorted(zip(model.feature_name(), model.feature_importance("gain")), key=lambda p: -p[1])[:20], flush=True)
    if args.validation_only:
        return
    full_dataset = lgb.Dataset(features, label=(y > 0).astype("uint8"), weight=np.where(y == 3, 3.0, 1.0), categorical_feature=categorical)
    full_model = lgb.train(params, full_dataset, num_boost_round=model.best_iteration)
    full_model.save_model(str(out / "model.txt"))
    use_three_way = three_way_score > max(model_score, mix_scores[best_mix_weight])
    use_rank_mix = use_three_way or mix_scores[best_mix_weight] > model_score
    if use_rank_mix:
        full_rank_idx = np.flatnonzero(active)
        full_rank_idx = full_rank_idx[np.argsort(search_ids[full_rank_idx], kind="stable")]
        all_rank_groups = keys.iloc[full_rank_idx].groupby("search_id", sort=False).size().to_numpy()
        full_rank_data = lgb.Dataset(base_features.iloc[full_rank_idx], label=y[full_rank_idx].astype("int8"), group=all_rank_groups, categorical_feature=categorical)
        full_rank_model = lgb.train(rank_params, full_rank_data, num_boost_round=rank_model.best_iteration)
        full_rank_model.save_model(str(out / "ranker.txt"))
    if use_three_way:
        full_unweighted_data = lgb.Dataset(features, label=(y > 0).astype("uint8"), categorical_feature=categorical)
        full_unweighted_model = lgb.train(params, full_unweighted_data, num_boost_round=unweighted_model.best_iteration)
        full_unweighted_model.save_model(str(out / "unweighted.txt"))
    test_base, test_keys, _ = load_features(data_dir / "test.csv.gz", out / "test_features.pkl")
    for c in categorical:
        test_base[c] = test_base[c].fillna(-1).astype("int32").astype("category")
    if args.no_extra_text:
        test_x = test_base
    else:
        test_extra = build_text_features(data_dir / "test.csv.gz", out / "extra_text_test.pkl")
        if len(test_extra) != len(test_base):
            raise ValueError("Extra text feature rows do not match test rows")
        test_x = pd.concat([test_base, test_extra], axis=1)
    scores = full_model.predict(test_x, num_threads=args.threads)
    if use_three_way:
        rank_scores = full_rank_model.predict(test_base, num_threads=args.threads)
        unweighted_scores = full_unweighted_model.predict(test_x, num_threads=args.threads)
        grp = test_keys.search_id.to_numpy()
        click_pct = pd.Series(scores).groupby(grp).rank(pct=True).to_numpy()
        unweighted_pct = pd.Series(unweighted_scores).groupby(grp).rank(pct=True).to_numpy()
        rank_pct = pd.Series(rank_scores).groupby(grp).rank(pct=True).to_numpy()
        scores = 0.375 * (click_pct + unweighted_pct) + 0.25 * rank_pct
    elif use_rank_mix:
        rank_scores = full_rank_model.predict(test_base, num_threads=args.threads)
        grp = test_keys.search_id.to_numpy()
        click_pct = pd.Series(scores).groupby(grp).rank(pct=True).to_numpy()
        rank_pct = pd.Series(rank_scores).groupby(grp).rank(pct=True).to_numpy()
        weight = float(best_mix_weight)
        scores = weight * rank_pct + (1 - weight) * click_pct
    elif blend_score > model_score:
        scores = 0.8 * scores + 0.2 * test_x.pctr.to_numpy()
    submission = test_keys[["search_id", "item_id"]].copy()
    submission["score"] = scores
    submission.to_csv(out / "submission.csv", index=False)
    print(f"wrote {out / 'submission.csv'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--rounds", type=int, default=1200)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--validation-day", type=int, default=4, choices=[1, 2, 3, 4])
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--no-extra-text", action="store_true", help="Reproduce the first submitted version")
    train(parser.parse_args())
