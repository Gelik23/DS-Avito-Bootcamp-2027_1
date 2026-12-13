"""Скрипт проверяет CatBoost отдельно от ансамбля LightGBM."""
from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from solution import load_features, ndcg10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--day', type=int, required=True, choices=[3, 4])
    args = parser.parse_args()
    day = args.day
    base, keys, y = load_features(Path('/Users/angelinatitova/Downloads/train.csv.gz'),
                                  Path('outputs/train_features.pkl'))
    extra = pd.read_pickle('outputs/extra_text_train.pkl')
    for column in ('category', 'location_id'):
        base[column] = base[column].fillna(-1).astype('int32').astype('category')
    x = pd.concat([base, extra], axis=1)
    train_mask = keys.day.lt(day).to_numpy()
    valid_mask = keys.day.eq(day).to_numpy()
    tx, vx = x.loc[train_mask], x.loc[valid_mask]
    ty, vy = y[train_mask], y[valid_mask]
    valid_keys = keys.loc[valid_mask]
    group = valid_keys.search_id.to_numpy()
    pct = lambda p: pd.Series(p).groupby(group).rank(pct=True).to_numpy()
    model_dir = Path('outputs_v3_day3' if day == 3 else 'outputs_v3')
    baseline = 0.375 * (pct(lgb.Booster(model_file=str(model_dir/'model_valid.txt')).predict(vx, num_threads=8))+
                        pct(lgb.Booster(model_file=str(model_dir/'unweighted_valid.txt')).predict(vx, num_threads=8)))
    baseline += 0.25*pct(lgb.Booster(model_file=str(model_dir/'ranker_valid.txt')).predict(base.loc[valid_mask], num_threads=8))
    gain = pct(lgb.Booster(model_file=f'outputs/gain_regression_day{day}.txt').predict(vx, num_threads=8))
    baseline = 0.75*baseline+0.25*gain
    for frame in (tx, vx):
        for column in ('category', 'location_id'):
            frame[column] = frame[column].astype('int32').astype(str)
    model = CatBoostClassifier(iterations=350,depth=6,learning_rate=0.05,
                               l2_leaf_reg=10,loss_function='Logloss',eval_metric='Logloss',
                               random_seed=42,thread_count=8,verbose=50,
                               od_type='Iter',od_wait=50)
    model.fit(tx,(ty>0).astype('uint8'),sample_weight=np.where(ty==3,3.0,1.0),
              cat_features=['category','location_id'],
              eval_set=(vx,(vy>0).astype('uint8')))
    pred = model.predict_proba(vx)[:,1]
    rank = pct(pred)
    print(day,'CatBoost trees',model.tree_count_,'alone',ndcg10(valid_keys,vy,pred),flush=True)
    print(day,'baseline',ndcg10(valid_keys,vy,baseline),flush=True)
    for weight in (0.1,0.25,0.5):
        print(day,'mix',weight,ndcg10(valid_keys,vy,(1-weight)*baseline+weight*rank),flush=True)
    model.save_model(f'outputs/catboost_day{day}.cbm')


if __name__ == '__main__':
    main()
