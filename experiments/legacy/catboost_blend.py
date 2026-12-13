"""Скрипт проверяет смесь с CatBoost и поправку за прошлые просмотры."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from solution import load_features, ndcg10


def main() -> None:
    base, keys, y = load_features(Path('/Users/angelinatitova/Downloads/train.csv.gz'),
                                  Path('outputs/train_features.pkl'))
    extra = pd.read_pickle('outputs/extra_text_train.pkl')
    for column in ('category', 'location_id'):
        base[column] = base[column].fillna(-1).astype('int32').astype('category')
    x = pd.concat([base, extra], axis=1)
    for day in (3, 4):
        valid_mask = keys.day.eq(day).to_numpy()
        past = keys.day.lt(day).to_numpy()
        vx = x.loc[valid_mask]
        valid_keys, valid_y = keys.loc[valid_mask], y[valid_mask]
        group = valid_keys.search_id.to_numpy()
        pct = lambda p: pd.Series(p).groupby(group).rank(pct=True).to_numpy()
        directory = Path('outputs_v3_day3' if day == 3 else 'outputs_v3')
        weighted = pct(lgb.Booster(model_file=str(directory/'model_valid.txt')).predict(vx,num_threads=8))
        unweighted = pct(lgb.Booster(model_file=str(directory/'unweighted_valid.txt')).predict(vx,num_threads=8))
        ranker = pct(lgb.Booster(model_file=str(directory/'ranker_valid.txt')).predict(base.loc[valid_mask],num_threads=8))
        gain = pct(lgb.Booster(model_file=f'outputs/gain_regression_day{day}.txt').predict(vx,num_threads=8))
        baseline = 0.28125*(weighted+unweighted)+0.1875*ranker+0.25*gain
        cat_x = vx.copy()
        for column in ('category','location_id'):
            cat_x[column] = cat_x[column].astype('int32').astype(str)
        model = CatBoostClassifier()
        model.load_model(f'outputs/catboost_day{day}.cbm')
        clicks = pd.DataFrame({'item_id':keys.loc[past,'item_id'],'click':(y[past]>0).astype('int8')}).groupby('item_id',sort=False).click.sum()
        bonus = np.log1p(valid_keys.item_id.map(clicks).fillna(0).to_numpy())
        for trees in (200,250,300,model.tree_count_):
            cat = pct(model.predict_proba(cat_x,ntree_end=trees,thread_count=8)[:,1])
            for weight in (0.4,0.5):
                score = (1-weight)*baseline+weight*cat
                vals = {str(b):round(ndcg10(valid_keys,valid_y,score+b*bonus),8) for b in (0,0.1)}
                print(day,trees,weight,vals,flush=True)


if __name__ == '__main__':
    main()
