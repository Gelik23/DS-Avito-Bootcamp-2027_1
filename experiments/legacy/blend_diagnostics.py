"""Скрипт сравнивает несколько поправок к скору модели."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from solution import load_features, ndcg10


def main() -> None:
    base, keys, y = load_features(Path('/Users/angelinatitova/Downloads/train.csv.gz'),
                                  Path('outputs/train_features.pkl'))
    extra = pd.read_pickle('outputs/extra_text_train.pkl')
    for column in ('category', 'location_id'):
        base[column] = base[column].fillna(-1).astype('int32').astype('category')
    text = pd.concat([base, extra], axis=1)
    for day in (3, 4):
        mask = keys.day.eq(day).to_numpy()
        past = keys.day.lt(day).to_numpy()
        x, xbase = text.loc[mask], base.loc[mask]
        valid_keys, valid_y = keys.loc[mask], y[mask]
        directory = Path('outputs_v3_day3' if day == 3 else 'outputs_v3')
        group = valid_keys.search_id.to_numpy()
        def rank(values):
            return pd.Series(values).groupby(group).rank(pct=True).to_numpy()
        weighted = rank(lgb.Booster(model_file=str(directory/'model_valid.txt')).predict(x, num_threads=8))
        unweighted = rank(lgb.Booster(model_file=str(directory/'unweighted_valid.txt')).predict(x, num_threads=8))
        ranker = rank(lgb.Booster(model_file=str(directory/'ranker_valid.txt')).predict(xbase, num_threads=8))
        gain = rank(lgb.Booster(model_file=f'outputs/gain_regression_day{day}.txt').predict(x, num_threads=8))
        base_score = 0.375 * (weighted + unweighted) + 0.25 * ranker
        history = pd.DataFrame({'item_id': keys.loc[past, 'item_id'], 'clicked': (y[past] > 0).astype('int8')})
        clicks = history.groupby('item_id', sort=False).clicked.sum()
        bonus = np.log1p(valid_keys.item_id.map(clicks).fillna(0).to_numpy())
        print(f'day {day} baseline {ndcg10(valid_keys, valid_y, base_score):.8f}', flush=True)
        for weight in (0.15, 0.20, 0.25, 0.30):
            mix = (1-weight) * base_score + weight * gain
            scores = {str(b): round(ndcg10(valid_keys, valid_y, mix+b*bonus), 8) for b in (0.0, 0.02, 0.05, 0.10)}
            print(f'day {day} gain {weight}: {scores}', flush=True)


if __name__ == '__main__':
    main()
