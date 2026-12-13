"""Скрипт проверяет модель поправки к исходному pctr."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit

from solution import load_features, ndcg10


def ranks(prediction: np.ndarray, search_id: pd.Series) -> np.ndarray:
    return pd.Series(prediction).groupby(search_id.to_numpy(), sort=False).rank(pct=True).to_numpy()


def calibrate_prior(z: np.ndarray, label: np.ndarray,
                    weight: np.ndarray | None) -> tuple[float, float]:
    w = np.ones_like(label, dtype=np.float64) if weight is None else weight
    w = w / w.sum()

    def objective(coef: np.ndarray) -> tuple[float, np.ndarray]:
        fitted = coef[0] + coef[1] * z
        loss = np.sum(w * (np.logaddexp(0, fitted) - label * fitted))
        residual = w * (expit(fitted) - label)
        gradient = np.array([residual.sum(), np.dot(residual, z)])
        return float(loss), gradient

    result = minimize(objective, [-3.0, 0.3], method="L-BFGS-B", jac=True,
                      bounds=[(None, None), (0.001, None)])
    if not result.success:
        raise RuntimeError(f"pctr calibration failed: {result.message}")
    return float(result.x[0]), float(result.x[1])


def incumbent(base: pd.DataFrame, x: pd.DataFrame, keys: pd.DataFrame,
              y: np.ndarray, valid: np.ndarray, day: int) -> np.ndarray:
    valid_keys = keys.loc[valid]
    ids = valid_keys.search_id
    model_dir = Path("outputs_v3_day3" if day == 3 else "outputs_v3")
    preds = {}
    for name, file_name, frame in (
        ("weighted", "model_valid.txt", x.loc[valid]),
        ("unweighted", "unweighted_valid.txt", x.loc[valid]),
        ("ranker", "ranker_valid.txt", base.loc[valid]),
    ):
        pred = lgb.Booster(model_file=str(model_dir / file_name)).predict(frame, num_threads=8)
        preds[name] = ranks(pred, ids)
    pred = lgb.Booster(model_file=f"outputs/gain_regression_day{day}.txt").predict(
        x.loc[valid], num_threads=8)
    preds["gain"] = ranks(pred, ids)
    score = 0.28125 * (preds["weighted"] + preds["unweighted"])
    score += 0.1875 * preds["ranker"] + 0.25 * preds["gain"]

    cat_x = x.loc[valid].copy()
    for column in ("category", "location_id"):
        cat_x[column] = cat_x[column].astype("int32").astype(str)
    cat = CatBoostClassifier()
    cat.load_model(f"outputs/catboost_day{day}.cbm")
    cat_pred = cat.predict_proba(cat_x, ntree_end=min(350, cat.tree_count_), thread_count=8)[:, 1]
    score = 0.5 * (score + ranks(cat_pred, ids))

    past = keys.day.lt(day).to_numpy()
    clicks = pd.DataFrame({"item_id": keys.loc[past, "item_id"],
                           "click": (y[past] > 0).astype("int8")}).groupby(
                               "item_id", sort=False).click.sum()
    return score + 0.1 * np.log1p(valid_keys.item_id.map(clicks).fillna(0).to_numpy())


def run(day: int, base: pd.DataFrame, extra: pd.DataFrame,
        keys: pd.DataFrame, y: np.ndarray, output: Path,
        prior_name: str) -> dict:
    train = keys.day.lt(day).to_numpy()
    valid = keys.day.eq(day).to_numpy()
    x = pd.concat([base, extra], axis=1)
    tx, vx = x.loc[train], x.loc[valid]
    vk, vy = keys.loc[valid], y[valid]
    z_train = logit(np.clip(tx.pctr.to_numpy(dtype=np.float64), 1e-5, 1 - 1e-5))
    z_valid = logit(np.clip(vx.pctr.to_numpy(dtype=np.float64), 1e-5, 1 - 1e-5))
    current = incumbent(base, x, keys, y, valid, day)
    metrics: dict = {
        "pctr": ndcg10(vk, vy, vx.pctr.to_numpy()),
        "incumbent": ndcg10(vk, vy, current),
        "variants": {},
    }
    print(f"day {day}: pctr {metrics['pctr']:.8f}, incumbent {metrics['incumbent']:.8f}", flush=True)
    params = {
        "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.045,
        "num_leaves": 31, "min_data_in_leaf": 300, "feature_fraction": 0.85,
        "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0,
        "verbosity": -1, "num_threads": 8, "seed": 42,
    }
    for name, weight in (("unweighted", None), ("contact_weighted", np.where(y[train] == 3, 3.0, 1.0))):
        coef = calibrate_prior(z_train, (y[train] > 0).astype(np.float64), weight) if prior_name == "calibrated" else (0.0, 1.0)
        prior_train = coef[0] + coef[1] * z_train
        prior_valid = coef[0] + coef[1] * z_valid
        print(f"day {day}, {name}: prior intercept {coef[0]:.5f}, slope {coef[1]:.5f}", flush=True)
        train_data = lgb.Dataset(tx, label=(y[train] > 0).astype("uint8"),
                                 weight=weight, init_score=prior_train,
                                 categorical_feature=["category", "location_id"])
        valid_data = lgb.Dataset(vx, label=(vy > 0).astype("uint8"),
                                 init_score=prior_valid, reference=train_data,
                                 categorical_feature=["category", "location_id"])
        model = lgb.train(params, train_data, num_boost_round=250,
                          valid_sets=[valid_data],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
        model.save_model(str(output / f"pctr_residual_day{day}_{prior_name}_{name}.txt"))
        trials = {}
        iterations = sorted({40, 80, 120, 160, 200, model.best_iteration})
        for iteration in iterations:
            if iteration > model.current_iteration():
                continue
            delta = model.predict(vx, num_iteration=iteration, raw_score=True, num_threads=8)
            adjusted = expit(prior_valid + delta)
            adjusted_rank = ranks(adjusted, vk.search_id)
            result = {"alone": ndcg10(vk, vy, adjusted)}
            for mix in (0.15, 0.30, 0.50):
                result[f"incumbent_mix_{mix}"] = ndcg10(vk, vy, (1 - mix) * current + mix * adjusted_rank)
            trials[str(iteration)] = result
            print(f"day {day}, {name}, trees {iteration}: {result}", flush=True)
        metrics["variants"][name] = {"prior_calibration": coef,
                                      "best_logloss_iteration": model.best_iteration,
                                      "trials": trials}
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", type=int, choices=[3, 4], required=True)
    parser.add_argument("--prior", choices=["raw", "calibrated"], default="raw")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    output = Path("outputs/pctr_residual")
    output.mkdir(exist_ok=True)
    base, keys, y = load_features(args.data_dir / "train.csv.gz",
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    results = run(args.day, base, extra, keys, y, output, args.prior)
    (output / f"metrics_day{args.day}_{args.prior}.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
