"""Educational housing cascade: a global fallback and validation-gated regional experts."""
from pathlib import Path
import argparse
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'artifacts'/'housing'
GROUP='ocean_proximity'
TARGET='median_house_value'

def score(y,p):
    return {'mae':float(mean_absolute_error(y,p)),'rmse':float(np.sqrt(mean_squared_error(y,p))),'r2':float(r2_score(y,p))}

def main(path):
    OUT.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(path)
    assert len(df)==20640 and df.columns.is_unique
    features=[x for x in df if x!=TARGET]
    numeric=[x for x in features if x!=GROUP]
    train,other=train_test_split(np.arange(len(df)),test_size=.4,stratify=df[GROUP],random_state=42)
    val,test=train_test_split(other,test_size=.5,stratify=df[GROUP].iloc[other],random_state=42)
    X,y=df[features],df[TARGET]
    preprocessing=ColumnTransformer([('numeric',SimpleImputer(strategy='median'),numeric),('region',OneHotEncoder(handle_unknown='ignore',sparse_output=False),[GROUP])])
    global_model=make_pipeline(preprocessing,RandomForestRegressor(n_estimators=120,max_depth=16,min_samples_leaf=2,random_state=42,n_jobs=2))
    global_model.fit(X.iloc[train],y.iloc[train])
    joblib.dump(global_model,OUT/'global.joblib',compress=3)
    rows=[]
    routes={}
    models={'global':global_model}
    for i,group in enumerate(sorted(df[GROUP].unique())):
        tr=train[X.iloc[train][GROUP].eq(group).to_numpy()]
        va=val[X.iloc[val][GROUP].eq(group).to_numpy()]
        base=score(y.iloc[va],global_model.predict(X.iloc[va])) if len(va)>1 else {'mae':float(mean_absolute_error(y.iloc[va],global_model.predict(X.iloc[va]))),'rmse':None,'r2':None}
        row={'region':group,'train_n':len(tr),'validation_n':len(va),'global_validation_mae':base['mae']}
        if len(tr)<100 or len(va)<30:
            routes[group]='global'
            rows.append({**row,'expert_validation_mae':None,'route':'global','reason':'Too few observations to validate a regional expert'})
            continue
        expert=make_pipeline(SimpleImputer(strategy='median'),HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=31,l2_regularization=1.0,random_state=42))
        expert.fit(X.iloc[tr][numeric],y.iloc[tr])
        expert_score=score(y.iloc[va],expert.predict(X.iloc[va][numeric]))
        name='expert_'+str(i)
        models[name]=expert
        joblib.dump(expert,OUT/(name+'.joblib'),compress=3)
        # Gate fixed before test: require at least 1% MAE improvement on validation.
        routes[group]=name if expert_score['mae']<.99*base['mae'] else 'global'
        rows.append({**row,'expert_validation_mae':expert_score['mae'],'route':routes[group],'reason':'Validation MAE gate: expert must improve global MAE by 1% or more'})
    def cascade(frame):
        result=global_model.predict(frame)
        names=np.array(['global']*len(frame),dtype=object)
        for group,name in routes.items():
            if name=='global': continue
            mask=frame[GROUP].eq(group).to_numpy()
            if mask.any(): result[mask]=models[name].predict(frame.loc[mask,numeric]); names[mask]=name
        return result,names
    p,routes_test=cascade(X.iloc[test])
    baseline=global_model.predict(X.iloc[test])
    summary={'educational':True,'dataset_url':'https://www.kaggle.com/datasets/camnugent/california-housing-prices','origin':'California housing districts, 1990 census; target is district median value, not a current individual-house appraisal','sha256_source_csv':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'n_rows':len(df),'features':features,'numeric_features':numeric,'target':TARGET,'group_feature':GROUP,'seed':42,'split_sizes':{'train':len(train),'validation':len(val),'test':len(test)},'routing_rule':'Global prediction first; replace with region expert only when expert validation MAE is at least 1% lower. ISLAND has insufficient training/validation examples and uses global. Routing is frozen before test.','routes':routes,'test_global':score(y.iloc[test],baseline),'test_cascade':score(y.iloc[test],p),'training_ranges':{c:{'min':float(X.iloc[train][c].min()),'max':float(X.iloc[train][c].max()),'median':float(X.iloc[train][c].median())} for c in numeric},'source_missing_total_bedrooms':int(df.total_bedrooms.isna().sum()),'target_capped_at':float(y.max()),'notice':'Historical USD, 1990 district-level observations; ceiling censoring at 500001. Random split is not a spatial generalization evaluation.'}
    (OUT/'metadata.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(rows).to_csv(OUT/'validation_routes.csv',index=False)
    pd.DataFrame({'row_id':test,'actual':y.iloc[test].to_numpy(),'global':baseline,'cascade':p,'route':routes_test,'region':X.iloc[test][GROUP].to_numpy()}).to_csv(OUT/'test_predictions.csv',index=False)
    pd.DataFrame({'row_id':np.concatenate([train,val,test]),'split':['train']*len(train)+['validation']*len(val)+['test']*len(test)}).to_csv(OUT/'splits.csv',index=False)
    X.iloc[test[:5]].to_csv(ROOT/'housing_sample.csv',index=False)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*.joblib')}
    (OUT/'model_hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    print(json.dumps({'routes':routes,'test_global':summary['test_global'],'test_cascade':summary['test_cascade']},indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=ROOT.parent/'data/california-housing/housing.csv')
    main(ap.parse_args().data)
