"""Educational project: train offline; the Streamlit application never fits models."""
from pathlib import Path
import hashlib
import json
import platform
import importlib.metadata
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT=Path(__file__).resolve().parent
ARTIFACTS=ROOT/'artifacts'

def main():
    ARTIFACTS.mkdir(exist_ok=True)
    data=load_wine(as_frame=True)
    X,y=data.data,data.target
    train,other=train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=42)
    validation,test=train_test_split(other,test_size=.5,stratify=y.iloc[other],random_state=42)
    configs={'shallow':{'n_estimators':100,'max_depth':2,'min_samples_leaf':4}, 'balanced':{'n_estimators':150,'max_depth':5,'min_samples_leaf':2}, 'deep':{'n_estimators':200,'max_depth':None,'min_samples_leaf':1}}
    results=[]
    for name,params in configs.items():
        model=RandomForestClassifier(**params,random_state=42,n_jobs=1)
        model.fit(X.iloc[train],y.iloc[train])
        pred=model.predict(X.iloc[validation])
        joblib.dump(model,ARTIFACTS/(name+'.joblib'),compress=3)
        results.append({'configuration':name,'validation_accuracy':accuracy_score(y.iloc[validation],pred),'validation_f1_macro':f1_score(y.iloc[validation],pred,average='macro'),'validation_balanced_accuracy':balanced_accuracy_score(y.iloc[validation],pred),**params})
    table=pd.DataFrame(results).sort_values(['validation_f1_macro','configuration'],ascending=[False,True])
    best=table.iloc[0]['configuration']
    model=joblib.load(ARTIFACTS/(best+'.joblib'))
    pred=model.predict(X.iloc[test])
    summary={'educational':True,'source':'https://archive.ics.uci.edu/dataset/109/wine','dataset_loader':'sklearn.datasets.load_wine; original real chemical measurements, not synthetic','n_rows':len(X),'features':list(X.columns),'target_names':data.target_names.tolist(),'seed':42,'split_sizes':{'train':len(train),'validation':len(validation),'test':len(test)},'selection_metric':'validation_f1_macro; alphabetical tie-break','selected_configuration':best,'test_metrics':{'accuracy':accuracy_score(y.iloc[test],pred),'f1_macro':f1_score(y.iloc[test],pred,average='macro')},'configurations':configs,'python':platform.python_version(),'versions':{p:importlib.metadata.version(p) for p in ['scikit-learn','joblib','numpy','pandas']},'training_ranges':{c:{'min':float(X.iloc[train][c].min()),'max':float(X.iloc[train][c].max()),'median':float(X.iloc[train][c].median())} for c in X.columns}}
    table.to_csv(ARTIFACTS/'validation_metrics.csv',index=False)
    pd.DataFrame({'row_id':test,'actual':y.iloc[test].to_numpy(),'predicted':pred}).to_csv(ARTIFACTS/'test_predictions.csv',index=False)
    pd.DataFrame({'row_id':np.concatenate([train,validation,test]),'split':['train']*len(train)+['validation']*len(validation)+['test']*len(test)}).to_csv(ARTIFACTS/'splits.csv',index=False)
    (ARTIFACTS/'metadata.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'sample.csv').write_text(X.iloc[test[:3]].to_csv(index=False),encoding='utf-8')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ARTIFACTS.glob('*.joblib')}
    (ARTIFACTS/'model_hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    print(json.dumps({'selected':best,'test':summary['test_metrics']},indent=2))

if __name__=='__main__': main()
