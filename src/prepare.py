"""Скрипт переводит исходные таблицы в Parquet. Запускать командой python src/prepare.py."""
import polars as pl

STR = {c: pl.Utf8 for c in ["search_id", "item_id", "query", "title"]}
STR["user_item_hours_since_view"] = pl.Float64

for name in ["train", "test"]:
    pl.read_csv(f"data/{name}.csv.gz", schema_overrides=STR).write_parquet(f"data/{name}.parquet")
    print(name, "ok")
