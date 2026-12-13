"""Скрипт сравнивает способы смешивания непрерывных скоров внутри выдачи."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import logit

from solution import load_features, ndcg10


def centered(values: np.ndarray, ids: pd.Series) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    mean = pd.Series(values).groupby(ids.to_numpy(), sort=False).transform("mean").to_numpy()
    z = values - mean
    return z / (z.std() + 1e-12)


def main() -> None:
    base, keys, y = load_features(Path("/Users/angelinatitova/Downloads/train.csv.gz"),
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    latest = pd.read_pickle("outputs/pctr_context/train_fold3_latest.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra], axis=1)
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        vx, vb = x.loc[valid], base.loc[valid]
        model_dir = Path("outputs_v3_day3" if day == 3 else "outputs_v3")
        predictions = {}
        for name, file_name, frame in (
            ("weighted", "model_valid.txt", vx),
            ("unweighted", "unweighted_valid.txt", vx),
            ("ranker", "ranker_valid.txt", vb),
        ):
            predictions[name] = lgb.Booster(model_file=str(model_dir / file_name)).predict(
                frame, num_threads=8)
        predictions["gain"] = lgb.Booster(
            model_file=f"outputs/gain_regression_day{day}.txt").predict(vx, num_threads=8)
        cat_x = vx.copy()
        for col in ("category", "location_id"):
            cat_x[col] = cat_x[col].astype("int32").astype(str)
        cat = CatBoostClassifier()
        cat.load_model(f"outputs/catboost_day{day}.cbm")
        predictions["cat"] = cat.predict_proba(
            cat_x, ntree_end=min(350, cat.tree_count_), thread_count=8)[:, 1]
        old = np.load(f"outputs/pctr_context/incumbent_day{day}.npy")
        delta = latest.loc[valid, "latest_delta"].to_numpy()
        baseline = old + 4.0 * delta
        row = {"old": ndcg10(vk, vy, old), "old_latest": ndcg10(vk, vy, baseline)}
        for transform in ("raw", "logit"):
            z = {}
            for name, prediction in predictions.items():
                if transform == "logit" and name in ("weighted", "unweighted", "cat"):
                    prediction = logit(np.clip(prediction, 1e-6, 1 - 1e-6))
                z[name] = centered(prediction, vk.search_id)
            continuous = (0.28125 * (z["weighted"] + z["unweighted"])
                          + 0.1875 * z["ranker"] + 0.25 * z["gain"])
            continuous = 0.5 * (continuous + z["cat"])
            row[transform] = ndcg10(vk, vy, continuous)
            old_z = centered(old, vk.search_id)
            for weight in (0.25, 0.5, 0.75):
                mixed = (1 - weight) * old_z + weight * continuous
                row[f"{transform}_mix_{weight}"] = ndcg10(vk, vy, mixed)
                row[f"{transform}_mix_{weight}_latest"] = ndcg10(
                    vk, vy, mixed + 4.0 * delta)
        results[str(day)] = row
        print(day, row, flush=True)
    Path("outputs/continuous_blend_experiment.json").write_text(json.dumps(results, indent=2),
                                                                   encoding="utf-8")


if __name__ == "__main__":
    main()
