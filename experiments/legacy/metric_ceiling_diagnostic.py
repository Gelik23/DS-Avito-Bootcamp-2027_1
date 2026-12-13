"""Скрипт разбирает ошибки модели на выдачах с одним действием."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pctr_residual_experiment import incumbent, ranks
from solution import load_features
from text_bonus_validation import per_search_ndcg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    base, keys, y = load_features(args.data_dir / "train.csv.gz",
                                  Path("outputs/train_features.pkl"))
    extra = pd.read_pickle("outputs/extra_text_train.pkl")
    match = pd.read_pickle("outputs/text_matching/train_features.pkl")
    for column in ("category", "location_id"):
        base[column] = base[column].fillna(-1).astype("int32").astype("category")
    x = pd.concat([base, extra], axis=1)
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        score = incumbent(base, x, keys, y, valid, day)
        score += 0.05*ranks(match.loc[valid, "query_bigram_coverage"].to_numpy(), vk.search_id)
        score += 0.1*np.log1p(base.loc[valid, "user_item_views_7d"].fillna(0).clip(lower=0).to_numpy())
        searches = vk.search_id.to_numpy()
        groups = pd.DataFrame({"search_id": searches, "positive": (vy>0).astype("int8")}).groupby(
            "search_id", sort=False).positive.sum()
        single = groups[groups==1].index
        selected = vk.search_id.isin(single).to_numpy()
        ranked = pd.DataFrame({"search_id": searches[selected], "item_id": vk.loc[selected,"item_id"].to_numpy(),
                               "score": score[selected], "positive": (vy[selected]>0)})
        ranked = ranked.sort_values(["search_id","score","item_id"],ascending=[True,False,True])
        ranked["position"] = ranked.groupby("search_id",sort=False).cumcount()+1
        positive_position = ranked.loc[ranked.positive,"position"].to_numpy()
        print(f"day {day}: active={int((groups>0).sum()):,}, single={len(single):,}, "
              f"median candidates={int(vk.groupby('search_id').size().loc[single].median())}",flush=True)
        print(f"day {day}: one-positive searches: top1={(positive_position<=1).mean():.4f}, "
              f"top3={(positive_position<=3).mean():.4f}, top10={(positive_position<=10).mean():.4f}, "
              f"NDCG={np.where(positive_position<=10,1/np.log2(positive_position+1),0).mean():.4f}",flush=True)
        print(f"day {day}: all active NDCG={per_search_ndcg(vk,vy,score).mean():.6f}",flush=True)


if __name__ == "__main__":
    main()
