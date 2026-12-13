"""Скрипт обучает модель и считает прогноз.

Режим valid обучает на днях 0-2 и проверяет NDCG@10 на днях 3-4.
Режим full обучает на всех днях train и сохраняет submission.csv.
Число деревьев можно указать после режима.

LightGBM предсказывает вероятность действия (target > 0). Контакт получает
вес 3. Данные обрабатываются по дням и хранятся на диске (memmap).
Прогнозы трех запусков с разными начальными числами (сидами)
объединяются по рангам внутри выдачи.
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, "src")
from metric import ndcg10

DROP = {"search_id", "item_id", "target", "day", "title_h", "query_h"}
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]
NEG_SEARCH_SHARE = float(os.environ.get("NEG_SHARE", "1.0"))
DEFAULT_ROUNDS = 900

COMMON = dict(
    learning_rate=0.02,
    num_leaves=31,
    min_data_in_leaf=500,
    feature_fraction=0.5,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10.0,
    num_threads=2,
    verbose=-1,
)
PARAMS = dict(COMMON, objective="binary", metric="auc", **json.loads(os.environ.get("PARAMS_JSON", "{}")))

PRIOR = 20.0
TE_KEYS = {
    "item": ["item_id"],
    "title": ["title_h"],
    "qt": ["query_h", "title_h"],
    "qi": ["query_h", "item_id"],
}


def te_stats(df, keys):
    return df.group_by(keys).agg(
        pl.col("target").sum().cast(pl.Float64).alias("s"),
        (pl.col("target") > 0).sum().cast(pl.Float64).alias("p"),
        pl.len().cast(pl.Float64).alias("n"),
    )


def te_columns(gm, gp, name):
    return [
        ((pl.col("s") + PRIOR * gm) / (pl.col("n") + PRIOR)).cast(pl.Float32).alias(f"{name}_te"),
        ((pl.col("p") + PRIOR * gp) / (pl.col("n") + PRIOR)).cast(pl.Float32).alias(f"{name}_te_pos"),
        pl.col("n").fill_null(0).cast(pl.Float32).alias(f"{name}_te_n"),
    ]


class TargetEncoder:
    """TargetEncoder считает среднюю метку для групп объявлений (таргет-энкодинг).

    Для обучающих строк исключает их день из расчета (out-of-fold).
    Для тестовых строк использует все дни обучения.
    """

    def __init__(self, base):
        self.gm, self.gp = base["target"].mean(), (base["target"] > 0).mean()
        self.tot = {n: te_stats(base, k) for n, k in TE_KEYS.items()}
        self.per_day = {n: te_stats(base, k + ["day"]).rename({"s": "sd", "p": "pd", "n": "nd"})
                        for n, k in TE_KEYS.items()}

    def transform(self, df, oof):
        for name, keys in TE_KEYS.items():
            df = df.join(self.tot[name], on=keys, how="left")
            if oof:
                df = (df.join(self.per_day[name], on=keys + ["day"], how="left")
                      .with_columns((pl.col(c) - pl.col(c + "d").fill_null(0)).alias(c) for c in ["s", "p", "n"])
                      .with_columns(pl.when(pl.col("n") > 0).then(pl.col(c)).otherwise(None).alias(c)
                                    for c in ["s", "p", "n"])
                      .drop("sd", "pd", "nd"))
            df = df.with_columns(te_columns(self.gm, self.gp, name)).drop("s", "p", "n")
        return df.with_columns(
            (pl.col(f"{n}_te") - pl.col(f"{n}_te").mean().over("search_id")).alias(f"{n}_te_dmean") for n in TE_KEYS)


KEYS = ["search_id", "item_id"]
EXTRA_FILES = [f for f in os.environ.get("EXTRA", "extra,extra_rep").split(",") if f]
TE_BASE_COLS = ["item_id", "title_h", "query_h", "day", "target"]


def load(name, searches=None, day=None):
    """Функция читает основные и дополнительные признаки для нужных выдач и дня."""
    lf = pl.scan_parquet(f"data/feat_{name}.parquet")
    if day is not None:
        lf = lf.filter(pl.col("day") == day)
    for extra in EXTRA_FILES:
        path = f"data/{extra}_{name}.parquet"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Не найдены дополнительные признаки {path}")
        lf = lf.join(pl.scan_parquet(path), on=KEYS, how="left")
    if searches is not None:
        lf = lf.join(searches.lazy(), on="search_id", how="semi")
    return lf.collect()


def pick_searches(light, seed=0):
    """Функция берет все выдачи с действием и часть выдач без действий."""
    s = light.group_by("search_id").agg(pl.col("target").max().alias("mx"))
    pos = s.filter(pl.col("mx") > 0).select("search_id")
    neg = s.filter(pl.col("mx") == 0).select("search_id").sort("search_id")
    if NEG_SEARCH_SHARE < 1.0:
        neg = neg.sample(fraction=NEG_SEARCH_SHARE, seed=seed)
    return pl.concat([pos, neg])


def build_matrix(name, encoder, oof, days, searches, n_rows, path):
    """Функция собирает признаки по дням в массив на диске (memmap)."""
    X, keys, feats, pos = None, [], None, 0
    for d in days:
        df = load(name, searches, day=d)
        if df.height == 0:
            continue
        df = encoder.transform(df, oof).sort("search_id")
        if feats is None:
            feats = [c for c in df.columns if c not in DROP]
            X = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n_rows, len(feats)))
        X[pos:pos + df.height] = df.select(pl.col(feats).cast(pl.Float32)).to_numpy()
        keys.append(df.select(KEYS + (["target"] if "target" in df.columns else [])))
        pos += df.height
        del df
        print(f"  {name} day {d}, {pos} rows", flush=True)
    if pos != n_rows:
        raise ValueError(f"Размер матрицы {name}. Ожидалось {n_rows} строк, получено {pos}")
    X.flush()
    return X, pl.concat(keys), feats


def train_models(X, y, feats, rounds):
    dtr = lgb.Dataset(X, (y > 0).astype(np.int8), weight=np.where(y > 0, y, 1.0).astype(np.float32),
                      feature_name=feats, free_raw_data=True)
    dtr.construct()
    models = []
    for seed in SEEDS:
        models.append(lgb.train({**PARAMS, "seed": seed}, dtr, rounds))
        print(f"seed {seed} done", flush=True)
    return models


def predict(models, X, keys, rounds, report=False):
    groups = keys["search_id"].to_numpy()
    pred = np.zeros(len(keys))
    for m in models:
        if report:
            kp = keys.to_pandas()
            for it in range(400, rounds + 1, 200):
                p = m.predict(X, num_iteration=it, num_threads=2)
                print(f"  iter={it} NDCG@10={ndcg10(kp.assign(score=p)):.4f}", flush=True)
        p = m.predict(X, num_threads=2)
        pred += pd.Series(p).groupby(groups).rank(pct=True).to_numpy()
    return pred / len(models)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "valid"
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_ROUNDS
    if mode not in {"valid", "full"}:
        raise ValueError("Режим должен быть valid или full")
    if rounds <= 0:
        raise ValueError("Число деревьев должно быть положительным")
    light = pl.read_parquet("data/feat_train.parquet", columns=["search_id"] + TE_BASE_COLS)
    fit_days = [0, 1, 2] if mode == "valid" else [0, 1, 2, 3, 4]
    fit_light = light.filter(pl.col("day").is_in(fit_days))
    encoder = TargetEncoder(fit_light.select(TE_BASE_COLS))
    tr_s = pick_searches(fit_light)
    n_tr = fit_light.join(tr_s, on="search_id", how="semi").height
    Xtr, ktr, feats = build_matrix("train", encoder, True, fit_days, tr_s, n_tr, "data/X_train.npy")
    ytr = ktr["target"].to_numpy()
    del fit_light, ktr
    models = train_models(Xtr, ytr, feats, rounds)
    del Xtr
    imp = pd.Series(models[-1].feature_importance("gain"), index=feats).sort_values(ascending=False)

    if mode == "valid":
        va_light = light.filter(pl.col("day") >= 3)
        va_s = va_light.group_by("search_id").agg(pl.col("target").max()).filter(pl.col("target") > 0).select("search_id")
        n_va = va_light.join(va_s, on="search_id", how="semi").height
        del light, va_light
        Xva, kva, _ = build_matrix("train", encoder, False, [3, 4], va_s, n_va, "data/X_valid.npy")
        pred = predict(models, Xva, kva, rounds, report=len(models) == 1)
        print("NDCG@10 valid (days 3-4)", round(ndcg10(kva.to_pandas().assign(score=pred)), 4))
        print(imp.head(40).to_string())
    else:
        del light
        n_te = pl.scan_parquet("data/feat_test.parquet").select(pl.len()).collect().item()
        test_days = pl.read_parquet("data/feat_test.parquet", columns=["day"])["day"].unique().sort().to_list()
        Xte, kte, _ = build_matrix("test", encoder, False, test_days, None, n_te, "data/X_test.npy")
        pred = predict(models, Xte, kte, rounds)
        sub = kte.to_pandas().assign(score=pred)
        sample = pd.read_csv("data/sample_submission.csv", usecols=KEYS, dtype=str)
        sub = sample.merge(sub, on=KEYS, how="left", validate="one_to_one")
        if sub.score.isna().any() or len(sub) != len(sample):
            raise ValueError("Не для всех пар из шаблона рассчитан score")
        sub.to_csv("submission.csv", index=False)
        print("submission.csv", len(sub))
        print(imp.head(20).to_string())


if __name__ == "__main__":
    main()
