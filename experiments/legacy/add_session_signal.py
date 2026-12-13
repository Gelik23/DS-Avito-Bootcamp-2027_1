"""Скрипт добавляет к прогнозу признак повторных показов одного покупателя."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pack_submission import align_predictions, pack_submission
from session_fingerprint import build_delta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("final_output_v15"))
    parser.add_argument("--output-dir", type=Path, default=Path("final_output_v16"))
    parser.add_argument("--test-features", type=Path, default=Path("outputs/test_features.pkl"))
    parser.add_argument("--raw-weight", type=float, default=20.0)
    parser.add_argument("--relative-weight", type=float, default=2.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_pickle(args.test_features)
    keys = raw[["search_id", "item_id"]]
    baseline = pd.read_csv(args.baseline_dir / "submission.csv",
                           dtype={"search_id": "string", "item_id": "string"},
                           keep_default_na=False)
    aligned = align_predictions(keys, baseline)
    score = aligned.score.to_numpy(dtype=np.float64)
    for day in sorted(raw.day.unique()):
        selected = np.flatnonzero(raw.day.eq(day).to_numpy())
        signal = build_delta(raw.iloc[selected].reset_index(drop=True), mode="global")
        positive = int((signal.jump.gt(0) | signal.relative_jump.gt(0)).sum())
        score[selected] += (args.raw_weight * np.maximum(0, signal.jump.to_numpy())
                            + args.relative_weight * np.maximum(0, signal.relative_jump.to_numpy()))
        print(f"day {int(day)}: {len(selected):,} rows, {positive:,} raised", flush=True)
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite prediction")
    submission = keys.copy()
    submission["score"] = score
    sample = pd.read_csv(args.data_dir / "sample_submission.csv",
                         usecols=["search_id", "item_id"],
                         dtype={"search_id": "string", "item_id": "string"},
                         keep_default_na=False)
    checked = align_predictions(sample, submission)
    checked.to_csv(args.output_dir / "submission.csv", index=False)
    compact = pack_submission(checked)
    (args.output_dir / "submission-top10.txt").write_text(compact, encoding="ascii")
    print(f"wrote {len(checked):,} finite scores, {len(compact):,} packed bytes", flush=True)


if __name__ == "__main__":
    main()
