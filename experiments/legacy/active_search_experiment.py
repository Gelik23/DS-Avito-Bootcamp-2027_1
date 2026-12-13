"""Скрипт проверяет обучение модели только на выдачах с действием."""
from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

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
    active = pd.Series(y).groupby(keys.search_id, sort=False).transform('max').gt(0).to_numpy()
    train_mask = keys.day.lt(day).to_numpy() & active
    valid_mask = keys.day.eq(day).to_numpy()
    eval_mask = valid_mask & active
    tx, vx, ex = x.loc[train_mask], x.loc[valid_mask], x.loc[eval_mask]
    ty, vy, ey = y[train_mask], y[valid_mask], y[eval_mask]
    valid_keys = keys.loc[valid_mask]
    group = valid_keys.search_id.to_numpy()
    pct = lambda p: pd.Series(p).groupby(group).rank(pct=True).to_numpy()
    model_dir = Path('outputs_v3_day3' if day == 3 else 'outputs_v3')
    baseline = 0.375 * (pct(lgb.Booster(model_file=str(model_dir/'model_valid.txt')).predict(vx, num_threads=8))+
                        pct(lgb.Booster(model_file=str(model_dir/'unweighted_valid.txt')).predict(vx, num_threads=8)))
    baseline += 0.25*pct(lgb.Booster(model_file=str(model_dir/'ranker_valid.txt')).predict(base.loc[valid_mask], num_threads=8))
    gain = pct(lgb.Booster(model_file=f'outputs/gain_regression_day{day}.txt').predict(vx, num_threads=8))
    final = 0.75*baseline+0.25*gain
    params = {'objective':'binary','metric':'binary_logloss','learning_rate':0.045,
              'num_leaves':31,'min_data_in_leaf':150,'feature_fraction':0.85,
              'bagging_fraction':0.85,'bagging_freq':1,'lambda_l2':10.0,
              'verbosity':-1,'num_threads':8,'seed':42}
    for name, weight in (('weighted',3.0),('unweighted',1.0)):
        tw = np.where(ty==3,weight,1.0)
        ew = np.where(ey==3,weight,1.0)
        train = lgb.Dataset(tx,label=(ty>0).astype('uint8'),weight=tw,categorical_feature=['category','location_id'])
        eval_set = lgb.Dataset(ex,label=(ey>0).astype('uint8'),weight=ew,reference=train,categorical_feature=['category','location_id'])
        model = lgb.train(params,train,num_boost_round=500,valid_sets=[eval_set],callbacks=[lgb.early_stopping(50,verbose=False)])
        pred = pct(model.predict(vx,num_threads=8))
        print(day,name,'trees',model.best_iteration,'alone',ndcg10(valid_keys,vy,pred),flush=True)
        for w in (0.1,0.25,0.5):
            print(day,name,'mix',w,ndcg10(valid_keys,vy,(1-w)*final+w*pred),flush=True)
        model.save_model(f'outputs/active_{name}_day{day}.txt')


if __name__ == '__main__':
    main()
