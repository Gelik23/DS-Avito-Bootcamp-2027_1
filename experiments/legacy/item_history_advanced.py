"""Скрипт проверяет историю объявления только по предыдущим дням."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pctr_residual_experiment import incumbent, ranks
from solution import load_features, ndcg10


def history(keys: pd.DataFrame, y: np.ndarray, pctr: pd.Series,
            day: int, valid: np.ndarray) -> pd.DataFrame:
    prior = keys.day.lt(day).to_numpy()
    observations = pd.DataFrame({
        "item_id": keys.loc[prior, "item_id"].to_numpy(),
        "clicks": (y[prior] > 0).astype("int8"),
        "contacts": (y[prior] == 3).astype("int8"),
        "expected": pctr.loc[prior].to_numpy(dtype="float32"),
    })
    aggregates = observations.groupby("item_id", sort=False).agg(
        impressions=("clicks", "size"), clicks=("clicks", "sum"),
        contacts=("contacts", "sum"), expected=("expected", "sum"),
    )
    return aggregates.reindex(keys.loc[valid, "item_id"]).fillna(0)


def run() -> None:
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
    results = {}
    for day in (3, 4):
        valid = keys.day.eq(day).to_numpy()
        vk, vy = keys.loc[valid], y[valid]
        current = incumbent(base, x, keys, y, valid, day)
        current += 0.05 * ranks(match.loc[valid, "query_bigram_coverage"].to_numpy(), vk.search_id)
        h = history(keys, y, base.pctr, day, valid)
        n = h.impressions.to_numpy()
        c = h.clicks.to_numpy()
        contact = h.contacts.to_numpy()
        expected = h.expected.to_numpy()
        print(f"day {day}: {len(vk):,} rows, {(n>0).sum():,} with history, "
              f"{(c>0).sum():,} with clicks, {(contact>0).sum():,} with contacts", flush=True)
        signals = {
            "past_contact": np.log1p(contact),
            "past_impression": np.log1p(n),
            "past_noclick": np.log1p(np.maximum(n-c, 0)),
            "past_click_rate": np.where(n>0, (c+0.1)/(n+2), 0),
            "past_contact_rate": np.where(n>0, (contact+0.02)/(n+2), 0),
            "past_click_residual": np.clip(c-expected, -3, 3),
            "past_contact_residual": np.clip(contact-0.1*expected, -3, 3),
        }
        score = {"current": ndcg10(vk, vy, current)}
        variants = {
            "contact_0.05": current+0.05*signals["past_contact"],
            "contact_0.10": current+0.10*signals["past_contact"],
            "contact_0.20": current+0.20*signals["past_contact"],
            "impression_-0.01": current-0.01*signals["past_impression"],
            "impression_-0.03": current-0.03*signals["past_impression"],
            "impression_+0.02": current+0.02*signals["past_impression"],
            "noclick_-0.02": current-0.02*signals["past_noclick"],
            "clickrate_0.10": current+0.10*signals["past_click_rate"],
            "clickresid_0.05": current+0.05*signals["past_click_residual"],
            "contactresid_0.05": current+0.05*signals["past_contact_residual"],
            "contactrate_0.10": current+0.10*signals["past_contact_rate"],
            "contact_0.10_impression_-0.01": current+0.10*signals["past_contact"]-0.01*signals["past_impression"],
        }
        for name, prediction in variants.items():
            score[name] = ndcg10(vk, vy, prediction)
        print(f"day {day}: "+", ".join(f"{name}={value:.8f}" for name,value in score.items()), flush=True)
        results[str(day)] = score
    output = Path("outputs/item_history_advanced.json")
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
