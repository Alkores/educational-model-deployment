"""Educational inference for the global -> regional housing cascade."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/housing'

def metadata(): return json.loads((OUT/'metadata.json').read_text(encoding='utf-8'))

def load_model(name):
    allowed=json.loads((OUT/'model_hashes.json').read_text())
    filename=name+'.joblib'
    if filename not in allowed: raise ValueError('Неизвестная модель каскада.')
    path=OUT/filename
    if hashlib.sha256(path.read_bytes()).hexdigest()!=allowed[filename]: raise ValueError('Файл модели повреждён.')
    return joblib.load(path)

def validate(frame):
    m=metadata()
    if not isinstance(frame,pd.DataFrame) or frame.empty: raise ValueError('Нужна непустая таблица.')
    if len(frame)>10000: raise ValueError('Не более 10000 строк за один запрос.')
    if not frame.columns.is_unique: raise ValueError('Названия столбцов должны быть уникальными.')
    if set(frame.columns)!=set(m['features']): raise ValueError('Нужны ровно признаки из образца CSV, без целевой стоимости и ID.')
    result=frame[m['features']].copy()
    if not result.ocean_proximity.isin(m['routes']).all(): raise ValueError('Неизвестная близость к океану. Используйте значения из образца или формы.')
    for col in m['numeric_features']:
        if pd.api.types.is_bool_dtype(result[col]): raise ValueError('Числовые признаки не могут быть True/False.')
        try: result[col]=pd.to_numeric(result[col],errors='raise').astype(float)
        except (ValueError,TypeError) as e: raise ValueError('Нечисловое значение в '+col) from e
        values=result[col].to_numpy()
        allowed_missing=col=='total_bedrooms'
        if np.isinf(values).any() or (not allowed_missing and np.isnan(values).any()): raise ValueError('Пропуски разрешены только для total_bedrooms; бесконечности запрещены.')
        if col=='longitude':
            if ((result[col]<-180)|(result[col]>180)).any(): raise ValueError('Долгота должна быть в пределах [-180,180].')
        elif col=='latitude':
            if ((result[col]<-90)|(result[col]>90)).any(): raise ValueError('Широта должна быть в пределах [-90,90].')
        elif ((result[col]<0)|(result[col]>1e7)).any(): raise ValueError('Отрицательные и чрезмерно большие значения недопустимы.')
    return result

def predict(frame):
    x=validate(frame)
    m=metadata()
    result=load_model('global').predict(x)
    routes=np.array(['global']*len(x),dtype=object)
    for group,name in m['routes'].items():
        if name=='global': continue
        mask=x.ocean_proximity.eq(group).to_numpy()
        if mask.any():
            result[mask]=load_model(name).predict(x.loc[mask,m['numeric_features']])
            routes[mask]=name
    return pd.DataFrame({'estimated_1990_usd':result,'selected_model':routes},index=frame.index)
