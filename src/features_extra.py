"""Скрипт считает дополнительные признаки для объявлений.

Он оценивает совпадение слов с учетом их редкости (IDF), сравнивает цены
и группирует похожие истории просмотров (псевдо-пользователь).
Результат сохраняется в data/extra_train.parquet и data/extra_test.parquet.
Запускать командой python src/features_extra.py после src/prepare.py.
"""
import math
import re
from collections import Counter

import numpy as np
import polars as pl

TOKEN_RE = re.compile(r"[0-9a-zа-я]+")
COLS = ["search_id", "item_id", "day", "category", "price", "query", "title",
        "user_views_7d", "user_logcat_views_7d", "user_logcat_median_view_price_7d"]


def tokens(s):
    if s is None:
        return []
    return [w[:5] for w in TOKEN_RE.findall(s.lower().replace("\u0451", "е"))]


def build_idf(titles):
    df = Counter()
    for t in titles:
        df.update(set(tokens(t)))
    n = len(titles)
    return {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in df.items()}, math.log(n + 1) + 1.0


def idf_feats(q, t, idf, default):
    qt, tt = set(tokens(q)), set(tokens(t))
    if not qt or not tt:
        return np.nan, np.nan, np.nan
    w = {x: idf.get(x, default) for x in qt}
    total = sum(w.values())
    matched = sum(v for x, v in w.items() if x in tt)
    missing = [v for x, v in w.items() if x not in tt]
    title_w = sum(idf.get(x, default) for x in tt)
    return matched / total, (max(missing) if missing else 0.0), matched / title_w


def main():
    tr = pl.read_parquet("data/train.parquet", columns=COLS).with_columns(pl.lit(0).alias("is_test"))
    te = pl.read_parquet("data/test.parquet", columns=COLS).with_columns(pl.lit(1).alias("is_test"))
    df = pl.concat([tr, te])
    del tr, te

    idf, default = build_idf(df["title"].unique().drop_nulls().to_list())
    pairs = df.select("query", "title").unique()
    arr = np.array([idf_feats(q, t, idf, default) for q, t in pairs.iter_rows()], dtype=np.float32)
    pairs = pairs.with_columns(pl.Series("idf_cover", arr[:, 0]), pl.Series("idf_miss_max", arr[:, 1]),
                               pl.Series("idf_title_share", arr[:, 2]))
    df = df.join(pairs, on=["query", "title"], how="left", nulls_equal=True)
    del pairs, arr
    df = df.with_columns(
        (pl.col("idf_cover").rank("average", descending=True).over("search_id") / pl.len().over("search_id")).alias("idf_cover_rk"),
        (pl.col("idf_cover") - pl.col("idf_cover").max().over("search_id")).alias("idf_cover_dmax"),
        (pl.col("idf_miss_max") - pl.col("idf_miss_max").min().over("search_id")).alias("idf_miss_dmin"),
    )

    lp = pl.col("price").clip(0, None).log1p()
    qn = pl.col("query").str.to_lowercase().str.strip_chars()
    df = df.with_columns(qn.alias("qn"))
    df = df.with_columns(
        (lp - lp.median().over(["qn", "category"])).alias("price_vs_query"),
        (lp - lp.median().over(["category"])).alias("price_vs_cat"),
        (pl.col("price") <= 10).cast(pl.Int8).alias("price_tiny"),
        ((pl.col("price") % 1000) == 0).cast(pl.Int8).alias("price_round"),
    )

    sk = df.group_by("search_id").agg(
        pl.col("user_logcat_views_7d").mode().first().alias("lv"),
        pl.col("user_logcat_median_view_price_7d").mode().first().alias("lp"),
    )
    df = df.join(sk, on="search_id", how="left")
    ukey = ["day", "user_views_7d", "category", "lv", "lp"]
    df = df.with_columns(pl.when(pl.col("user_views_7d") > 0).then(pl.lit(1)).otherwise(None).alias("u_ok"))
    df = df.with_columns(
        pl.col("search_id").n_unique().over(ukey).alias("u_ns"),
        pl.col("qn").n_unique().over(ukey).alias("u_nq"),
        pl.col("search_id").n_unique().over(ukey + ["qn"]).alias("u_q_ns"),
        pl.col("search_id").n_unique().over(ukey + ["item_id"]).alias("u_item_shows"),
    )
    df = df.with_columns(
        (pl.col("u_item_shows") / pl.col("u_ns")).alias("u_item_share"),
        (pl.col("u_item_shows") - pl.col("u_item_shows").mean().over("search_id")).alias("u_item_shows_dmean"),
    )
    ucols = ["u_ns", "u_nq", "u_q_ns", "u_item_shows", "u_item_share", "u_item_shows_dmean"]
    df = df.with_columns([(pl.col(c) * pl.col("u_ok")).cast(pl.Float32).alias(c) for c in ucols])

    out = ["search_id", "item_id", "idf_cover", "idf_miss_max", "idf_title_share", "idf_cover_rk",
           "idf_cover_dmax", "idf_miss_dmin", "price_vs_query", "price_vs_cat", "price_tiny", "price_round"] + ucols
    df = df.with_columns([pl.col(c).cast(pl.Float32) for c in out[2:]])
    df.filter(pl.col("is_test") == 0).select(out).write_parquet("data/extra_train.parquet")
    df.filter(pl.col("is_test") == 1).select(out).write_parquet("data/extra_test.parquet")
    print("extra features", len(out) - 2)


if __name__ == "__main__":
    main()
