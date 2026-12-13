"""Скрипт считает признаки повторных показов объявления.

Он оценивает время между показами по возрасту объявления, сравнивает изменение
pctr у этого объявления и у других объявлений в тех же выдачах.
Похожие истории просмотров объединяются в условного покупателя
(псевдо-пользователь). Это дает сигнал о возможном действии после показа.

Результат сохраняется в data/extra_rep_train.parquet и data/extra_rep_test.parquet.
Запускать командой python src/features_repeat.py.
"""
import polars as pl
from polars import col as c

USER = ["day", "user_known", "user_views_7d", "user_logcat_views_7d",
        "user_logcat_median_view_price_7d", "category"]
MAX_DT = 5 * 3600
EPS = 5e-4
FIELDS = ["res", "lr", "dt", "m", "z"]


def repeat_features(name):
    d = pl.read_parquet(f"data/{name}.parquet",
                        columns=["search_id", "item_id", "pctr", "item_age_days"] + USER)
    d = d.with_columns(key=pl.struct(USER + ["item_id"]).hash())
    x = d.filter(pl.len().over("key") > 1).select(
        "search_id", "item_id", "key", c("item_age_days").alias("age"), c("pctr").alias("p"))

    z = (x.join(x.select("search_id", "key", "age", "p"), on="key", suffix="2")
         .filter(c("search_id") != c("search_id2"))
         .with_columns(dt=(c("age2") - c("age")) * 86400.0,
                       lr=((c("p2") + EPS) / (c("p") + EPS)).log())
         .filter(c("dt").abs() < MAX_DT))
    pair = ["search_id", "search_id2"]
    z = z.with_columns(rmed=c("lr").median().over(pair), rstd=c("lr").std().over(pair),
                       m=pl.len().over(pair))
    z = z.with_columns(res=c("lr") - c("rmed"),
                       z=(c("lr") - c("rmed")) / (c("rstd").fill_null(0) + 1e-3))

    out = d.select("search_id", "item_id")
    for prefix, cond in [("rep_next_", c("dt") > 0), ("rep_prev_", c("dt") < 0)]:
        sub = z.filter(cond).with_columns(adt=c("dt").abs()).sort("adt")
        agg = sub.group_by(["search_id", "item_id"]).agg(
            [c(f).first().alias(prefix + f) for f in FIELDS]
            + [c("res").max().alias(prefix + "res_max"), c("res").min().alias(prefix + "res_min"),
               c("z").max().alias(prefix + "z_max"), pl.len().alias(prefix + "cnt")])
        out = out.join(agg, on=["search_id", "item_id"], how="left")
    feats = [col for col in out.columns if col.startswith("rep_")]
    out = out.with_columns([c(f).cast(pl.Float32) for f in feats])
    out = out.with_columns(
        (c("rep_next_res").fill_null(0) - c("rep_next_res").fill_null(0).max().over("search_id")).alias("rep_next_res_dmax"),
        (c("rep_next_res").fill_null(0).rank("average", descending=True).over("search_id")
         / pl.len().over("search_id")).cast(pl.Float32).alias("rep_next_res_rk"),
    )
    out.write_parquet(f"data/extra_rep_{name}.parquet")
    print(name, "pairs", z.height, "rows with later repeat", out["rep_next_cnt"].is_not_null().sum())


if __name__ == "__main__":
    for n in ["train", "test"]:
        repeat_features(n)
