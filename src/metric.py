"""Считает NDCG@10 по выдачам с действием. Равные скоры сортирует по item_id."""

import numpy as np
import pandas as pd


def ndcg10(df, score_col="score", k=10):
    d = df[["search_id", "item_id", "target", score_col]].sort_values(
        ["search_id", score_col, "item_id"], ascending=[True, False, True])
    pos = d.groupby("search_id", sort=False).cumcount().to_numpy()
    disc = np.where(pos < k, 1.0 / np.log2(pos + 2), 0.0)
    dcg = pd.Series(d["target"].to_numpy() * disc).groupby(d["search_id"].to_numpy()).sum()
    ideal = d.sort_values(["search_id", "target"], ascending=[True, False])
    ipos = ideal.groupby("search_id", sort=False).cumcount().to_numpy()
    idisc = np.where(ipos < k, 1.0 / np.log2(ipos + 2), 0.0)
    idcg = pd.Series(ideal["target"].to_numpy() * idisc).groupby(ideal["search_id"].to_numpy()).sum()
    m = idcg > 0
    return float((dcg[m] / idcg[m]).mean())
