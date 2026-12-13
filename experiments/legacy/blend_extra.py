"""Скрипт сравнивает смеси прогнозов после проверки текстовых признаков."""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from solution import load_features, ndcg10


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--day", type=int, required=True)
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()
    out = Path("outputs")
    x, keys, y = load_features(Path(args.data_dir) / "train.csv.gz", out / "train_features.pkl")
    extra = pd.read_pickle(out / "extra_text_train.pkl")
    mask = (keys.day == args.day).to_numpy()
    vx = x.loc[mask].copy()
    ex = pd.concat([vx.reset_index(drop=True), extra.loc[mask].reset_index(drop=True)], axis=1)
    for frame in (vx, ex):
        for c in ("category", "location_id"):
            frame[c] = frame[c].fillna(-1).astype("int32").astype("category")
    vk, vy = keys.loc[mask], y[mask]
    base = out if args.day == 4 else Path("outputs_day3")
    models = {
        "weighted": (base / "model_valid.txt", vx),
        "unweighted": (base / "unweighted_valid.txt", vx),
        "ranker": (base / "ranker_valid.txt", vx),
        "weighted_extra": (out / f"extra_contact_weighted_day{args.day}.txt", ex),
        "unweighted_extra": (out / f"extra_unweighted_day{args.day}.txt", ex),
    }
    group = vk.search_id.to_numpy()
    ranks = {}
    for name, (path, frame) in models.items():
        pred = lgb.Booster(model_file=str(path)).predict(frame, num_threads=8)
        ranks[name] = pd.Series(pred).groupby(group).rank(pct=True).to_numpy()
    candidates = {
        "current": .375 * (ranks["weighted"] + ranks["unweighted"]) + .25 * ranks["ranker"],
        "replace_text": .375 * (ranks["weighted_extra"] + ranks["unweighted_extra"]) + .25 * ranks["ranker"],
        "average_text": .1875 * (ranks["weighted"] + ranks["unweighted"] + ranks["weighted_extra"] + ranks["unweighted_extra"]) + .25 * ranks["ranker"],
        "extra_only": .5 * (ranks["weighted_extra"] + ranks["unweighted_extra"]),
    }
    for name, score in candidates.items():
        print(name, ndcg10(vk, vy, score), flush=True)


if __name__ == "__main__":
    main()
