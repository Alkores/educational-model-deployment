"""Educational inference contract. No training and no untrusted pickle uploads."""
from pathlib import Path
import json
import hashlib
import joblib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
ARTIFACTS=ROOT/'artifacts'
MAX_ROWS=10_000


def metadata():
    return json.loads((ARTIFACTS/'metadata.json').read_text(encoding='utf-8'))


def validate_frame(frame):
    features=metadata()['features']
    if not isinstance(frame,pd.DataFrame): raise ValueError('Ожидается таблица CSV.')
    if frame.empty: raise ValueError('Таблица пуста: добавьте хотя бы одну строку.')
    if len(frame)>MAX_ROWS: raise ValueError(f'Разрешено не более {MAX_ROWS} строк.')
    if not frame.columns.is_unique: raise ValueError('Названия столбцов не должны повторяться.')
    missing=sorted(set(features)-set(frame.columns))
    extra=sorted(set(frame.columns)-set(features))
    if missing or extra: raise ValueError(f'Структура CSV не соответствует образцу. Отсутствуют: {missing}; лишние: {extra}.')
    if any(pd.api.types.is_bool_dtype(frame[c]) for c in features): raise ValueError('Признаки должны быть числами, не логическими значениями.')
    try: clean=frame[features].apply(pd.to_numeric,errors='raise').astype(float)
    except (TypeError,ValueError) as e: raise ValueError('Все признаки должны содержать числа. Проверьте CSV.') from e
    if not np.isfinite(clean.to_numpy()).all(): raise ValueError('Пропуски, бесконечности и NaN недопустимы.')
    if (clean<0).any().any(): raise ValueError('Химические измерения не могут быть отрицательными.')
    if (clean>1e6).any().any(): raise ValueError('Значения больше 1 000 000 недопустимы: проверьте единицы измерения.')
    return clean


def load_model(configuration):
    if configuration not in metadata()['configurations']: raise ValueError('Неизвестная конфигурация модели.')
    path=ARTIFACTS/(configuration+'.joblib')
    expected=json.loads((ARTIFACTS/'model_hashes.json').read_text(encoding='utf-8'))[path.name]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected: raise ValueError('Файл модели повреждён; восстановите учебные артефакты.')
    return joblib.load(path)


def predict(frame,configuration):
    clean=validate_frame(frame)
    model=load_model(configuration)
    prediction=model.predict(clean)
    result=pd.DataFrame({'class_id':prediction,'class_name':[metadata()['target_names'][i] for i in prediction]},index=frame.index)
    probabilities=model.predict_proba(clean)
    for i,name in enumerate(metadata()['target_names']): result['p_'+name]=probabilities[:,i]
    return result
