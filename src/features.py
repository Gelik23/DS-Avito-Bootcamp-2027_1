"""Скрипт считает признаки для обучения и теста.

Он берет data/train.parquet и data/test.parquet после src/prepare.py.
Результат сохраняется в data/feat_train.parquet и data/feat_test.parquet.
Запускать командой python src/features.py.
"""
import re

import numpy as np
import polars as pl

TOKEN_RE = re.compile(r"[0-9a-zа-я]+")


def tokens(s):
    if s is None:
        return []
    return TOKEN_RE.findall(s.lower().replace("\u0451", "е"))


def trigrams(s):
    s = " " + s + " "
    return {s[i:i + 3] for i in range(len(s) - 2)}


def text_pair_features(q, t):
    qt, tt = tokens(q), tokens(t)
    if not qt or not tt:
        return (np.nan,) * 9
    qs, ts = set(qt), set(tt)
    exact = len(qs & ts) / len(qs)
    tpref = {w[:4] for w in ts}
    pref = sum(w[:4] in tpref for w in qs) / len(qs)
    rev = sum(w[:4] in {x[:4] for x in qs} for w in ts) / len(ts)
    qn = {w for w in qs if w.isdigit()}
    num = (len(qn & ts) / len(qn)) if qn else np.nan
    qj, tj = " ".join(qt), " ".join(tt)
    a, b = trigrams(qj), trigrams(tj)
    jac = len(a & b) / len(a | b)
    cover = len(a & b) / len(a)
    first = float(tt[0][:4] == qt[0][:4])
    allin = float(pref == 1.0)
    return exact, pref, rev, num, jac, cover, first, allin, float(len(tt))


TEXT_COLS = ["tx_exact", "tx_pref", "tx_rev", "tx_num", "tx_jac", "tx_cover",
             "tx_first", "tx_allin", "tx_title_len"]


def add_text(df):
    pairs = df.select("query", "title").unique()
    vals = [text_pair_features(q, t) for q, t in pairs.iter_rows()]
    arr = np.array(vals, dtype=np.float32)
    feats = pairs.with_columns([pl.Series(c, arr[:, i]) for i, c in enumerate(TEXT_COLS)])
    df = df.join(feats, on=["query", "title"], how="left", nulls_equal=True)
    return df.with_columns(
        pl.col("query").map_elements(lambda s: len(tokens(s)), return_dtype=pl.Int32).alias("q_len"),
        pl.col("title").str.contains("[скрыто]", literal=True).cast(pl.Int8).alias("title_hidden"),
    )


def in_search_feats(df, col, prefix, desc=True):
    s = pl.col(col)
    over = "search_id"
    return [
        (s.rank("average", descending=desc).over(over) / pl.len().over(over)).alias(f"{prefix}_rk"),
        (s - s.mean().over(over)).alias(f"{prefix}_dmean"),
        ((s - s.mean().over(over)) / (s.std().over(over) + 1e-6)).alias(f"{prefix}_z"),
        (s - s.max().over(over)).alias(f"{prefix}_dmax"),
    ]


def build(train, test):
    train = train.with_columns(pl.lit(0).alias("is_test"))
    test = test.with_columns(pl.lit(1).alias("is_test"), pl.lit(None, dtype=pl.Int64).alias("target"))
    df = pl.concat([train, test.select(train.columns)], how="vertical")

    df = df.with_columns(
        pl.col("price").clip(0, None).log1p().alias("log_price"),
        pl.col("item_age_days").log1p().alias("log_age"),
        pl.len().over("search_id").alias("n_items"),
    )
    df = add_text(df)

    rel = []
    for col, p in [("pctr", "pctr"), ("log_price", "price"), ("log_age", "age"),
                   ("tx_pref", "txp"), ("tx_jac", "txj"), ("tx_cover", "txc")]:
        rel += in_search_feats(df, col, p)
    df = df.with_columns(rel)
    df = df.with_columns(
        (pl.col("pctr") / (pl.col("pctr").sum().over("search_id") + 1e-6)).alias("pctr_share"),
        (pl.col("log_price") - pl.col("log_price").median().over("search_id")).alias("price_dmed"),
        pl.col("pctr").max().over("search_id").alias("pctr_smax"),
        pl.col("pctr").mean().over("search_id").alias("pctr_smean"),
        pl.col("tx_pref").mean().over("search_id").alias("txp_smean"),
    )

    loc_cnt = pl.len().over(["search_id", "location_id"])
    df = df.with_columns((loc_cnt / pl.col("n_items")).alias("loc_share"))
    df = df.with_columns(
        (pl.col("loc_share") == pl.col("loc_share").max().over("search_id")).cast(pl.Int8).alias("loc_is_mode"),
        pl.len().over("location_id").alias("loc_freq"),
    )

    df = df.with_columns(
        pl.len().over("item_id").alias("item_cnt"),
        pl.col("pctr").mean().over("item_id").alias("item_pctr_mean"),
        pl.col("pctr_rk").mean().over("item_id").alias("item_pctr_rk_mean"),
        pl.col("search_id").n_unique().over(["item_id", "day"]).alias("item_cnt_day"),
        pl.col("query").n_unique().over("item_id").alias("item_nq"),
        pl.len().over("title").alias("title_cnt"),
        pl.len().over(["search_id", "title"]).alias("title_dup_in_search"),
        pl.len().over("query").alias("query_cnt"),
    )
    df = df.with_columns(
        (pl.col("pctr") - pl.col("item_pctr_mean")).alias("pctr_vs_item"),
        (pl.col("item_cnt_day") / pl.col("item_cnt")).alias("item_day_share"),
    )

    df = df.with_columns(
        pl.col("user_item_views_7d").fill_null(0).gt(0).cast(pl.Int8).alias("seen_item"),
        pl.col("user_item_views_7d").fill_null(0).sum().over("search_id").alias("seen_in_search"),
        (pl.col("user_logcat_views_7d") / (pl.col("user_views_7d") + 1)).alias("logcat_ratio"),
        pl.col("price_vs_user_logcat_median_7d").abs().alias("abs_price_vs_user"),
    )
    df = df.with_columns(
        (pl.col("abs_price_vs_user").rank("average").over("search_id") / pl.col("n_items")).alias("upr_rk"),
        (pl.col("abs_price_vs_user") - pl.col("abs_price_vs_user").mean().over("search_id")).alias("upr_dmean"),
    )
    return df


def main():
    train = pl.read_parquet("data/train.parquet")
    test = pl.read_parquet("data/test.parquet")
    df = build(train, test)
    df = df.with_columns(
        pl.col("title").str.to_lowercase().hash().alias("title_h"),
        pl.col("query").str.to_lowercase().str.strip_chars().hash().alias("query_h"),
    )
    df = df.drop("query", "title")
    float_cols = [c for c, t in df.schema.items() if t == pl.Float64]
    df = df.with_columns([pl.col(c).cast(pl.Float32) for c in float_cols])
    df.filter(pl.col("is_test") == 0).drop("is_test").write_parquet("data/feat_train.parquet")
    df.filter(pl.col("is_test") == 1).drop("is_test", "target").write_parquet("data/feat_test.parquet")
    print("features", df.width, "rows", df.height)


if __name__ == "__main__":
    main()
