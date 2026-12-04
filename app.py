"""Учебное приложение. Модели обучены заранее; здесь только предсказание."""
from pathlib import Path
import io
import csv
import pandas as pd
import streamlit as st
from inference import metadata, predict, validate_frame

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Учебная лаборатория · Wine',page_icon='🧪',layout='wide')
# Laboratory notebook: white/blue paper, violet analytical emphasis; no external fonts or trackers.
st.markdown('''<style>
.stApp{background:#f5f8fc;color:#192b44}
h1,h2,h3{font-family:Georgia,serif;letter-spacing:-.02em}
[data-testid="stSidebar"]{background:#e6eef8}
[data-testid="stMetric"]{border-left:4px solid #6547a4;padding-left:14px}
</style>''',unsafe_allow_html=True)
st.title('Химический профиль вина')
st.warning('Учебный проект по развёртыванию моделей. Не предназначен для производственных решений или оценки безопасности продуктов.')
st.caption('Практики 12–13 · UCI Wine · три заранее обученные конфигурации Random Forest')
m=metadata()
labels={'shallow':'Неглубокий лес · depth 2','balanced':'Сбалансированный лес · depth 5','deep':'Полный лес · без ограничения глубины'}
with st.sidebar:
    st.header('Модель и данные')
    choice=st.selectbox('Конфигурация',list(labels),format_func=labels.get)
    st.json(m['configurations'][choice],expanded=True)
    st.caption('Выбор меняет сохранённую модель, но не запускает обучение.')
    st.link_button('Источник данных UCI',m['source'])
    st.download_button('Скачать образец CSV',(ROOT/'sample.csv').read_bytes(),'wine_sample.csv','text/csv')
    st.caption('Учебная классификация трёх сортов винограда по 13 измерениям.')
manual,upload,quality=st.tabs(['Ввод измерений','Загрузка CSV','Качество и ограничения'])

def show(frame, source):
    try:
        clean=validate_frame(frame)
        ranges=m['training_ranges']
        outside=[c for c in clean if ((clean[c]<ranges[c]['min']) | (clean[c]>ranges[c]['max'])).any()]
        if outside: st.warning('Значения вне диапазона обучающей выборки: '+', '.join(outside)+'. Прогноз может быть ненадёжен.')
        result=predict(clean,choice)
        st.subheader('Прогноз сохранённой модели')
        st.dataframe(result,width='stretch')
        if len(result)==1:
            st.bar_chart(result.filter(like='p_').iloc[0].rename('Вероятность'))
        else:
            st.bar_chart(result.class_name.value_counts().rename('Количество'))
        st.caption('Вероятности модели не калиброваны и не являются гарантией правильности.')
        st.download_button('Скачать предсказания',result.to_csv(index=False).encode('utf-8'),'educational_wine_predictions.csv','text/csv',key='download_'+source)
    except ValueError as e: st.error(str(e))

with manual:
    st.write('Введите химические измерения в тех же единицах, что и в UCI Wine. Исходные названия признаков сохранены для точного соответствия CSV.')
    with st.form('manual'):
        cols=st.columns(3)
        values={}
        for i,feature in enumerate(m['features']):
            with cols[i%3]: values[feature]=st.number_input(feature,min_value=0.0,max_value=1_000_000.0,value=m['training_ranges'][feature]['median'],format='%.4f')
        submitted=st.form_submit_button('Определить сорт')
    if submitted: show(pd.DataFrame([values]), 'manual')
with upload:
    st.write('CSV с заголовком, 13 признаками и максимум 10 000 строк. Целевой класс и ID добавлять не нужно. Данные обрабатываются в памяти, без записи на диск.')
    file=st.file_uploader('CSV с измерениями',type=['csv'])
    if file is not None:
        if file.size>2*1024*1024: st.error('Файл больше 2 МБ. Уменьшите таблицу.')
        else:
            try:
                text=file.getvalue().decode('utf-8-sig')
                header=next(csv.reader(io.StringIO(text)),[])
                if len(header)!=len(set(header)): raise ValueError('Названия столбцов не должны повторяться.')
                frame=pd.read_csv(io.StringIO(text),nrows=10_001)
                show(frame, 'csv')
            except (ValueError,UnicodeError,pd.errors.ParserError,pd.errors.EmptyDataError) as e:
                st.error('Не удалось прочитать корректный CSV: '+str(e))
with quality:
    st.subheader('Единое разбиение и сравнение')
    st.write('178 реальных измерений. Стратифицированные train/validation/test: 106/36/36; seed=42. Конфигурация выбрана по macro-F1 на validation; при равенстве — по имени. Тест использован только для выбранной конфигурации.')
    st.dataframe(pd.read_csv(ROOT/'artifacts/validation_metrics.csv'),width='stretch')
    st.write('Выбранная конфигурация:',m['selected_configuration'])
    a,b=st.columns(2)
    a.metric('Test accuracy',f"{m['test_metrics']['accuracy']:.3f}")
    b.metric('Test macro-F1',f"{m['test_metrics']['f1_macro']:.3f}")
    st.write('Небольшая выборка из одного региона Италии: модель не проверена на винах других регионов. Единственное разбиение не доказывает устойчивость результатов. Это учебная демонстрация инференса, а не промышленный анализатор.')
st.divider()
st.caption('Учебный проект · модели обучены вне приложения · персональные данные не требуются')
