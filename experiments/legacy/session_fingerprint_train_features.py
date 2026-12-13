"""Модуль считает признаки истории покупателя для временной проверки."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from session_fingerprint import build_delta


def main() -> None:
    raw = pd.read_pickle("outputs/train_features.pkl")
    result = np.zeros((len(raw), 3), dtype=np.float32)
    for day in sorted(raw.day.unique()):
        day_idx = np.flatnonzero(raw.day.eq(day).to_numpy())
        search_codes = pd.factorize(raw.search_id.to_numpy()[day_idx], sort=False)[0]
        for fold in range(3):
            selected = day_idx[search_codes % 3 == fold]
            block = build_delta(raw.iloc[selected].reset_index(drop=True), mode="global")
            result[selected] = block.to_numpy(dtype=np.float32)
            print(f"day {int(day)} fold {fold}: {len(selected):,} rows, "
                  f"{int(block.has_next.sum()):,} linked", flush=True)
    columns = ["session_jump", "session_relative_jump", "session_has_next"]
    features = pd.DataFrame(result, columns=columns)
    output = Path("outputs/session_fingerprint/train_fold3.pkl")
    output.parent.mkdir(exist_ok=True, parents=True)
    features.to_pickle(output)
    print(output, features.shape, flush=True)


if __name__ == "__main__":
    main()
