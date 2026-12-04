"""Учебная практика 11: каскад моделей стоимости недвижимости, только инференс."""
from pathlib import Path
import csv
import io
import pandas as pd
import streamlit as st
from housing_inference import metadata,predict,validate
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Учебный каскад · Недвижимость',page_icon='🏘️',layout='wide')
st.title('Стоимость жилья: региональный каскад')
st.warning('Учебный проект. Данные Калифорнии за 1990 год: прогноз медианной стоимости жилья в районе, а не современная рыночная оценка отдельного дома.')
m=metadata()
st.caption('Сначала общая модель; затем региональный эксперт, только если он улучшил validation MAE минимум на 1%. Обучение выполнено заранее.')
labels={'longitude':'Долгота','latitude':'Широта','housing_median_age':'Медианный возраст жилья, лет','total_rooms':'Число комнат во всём районе','total_bedrooms':'Число спален во всём районе','population':'Население района','households':'Количество домохозяйств','median_income':'Медианный доход, десятки тысяч USD (1990)'}
regions={'<1H OCEAN':'Менее часа до океана','INLAND':'Внутренние районы','ISLAND':'Остров','NEAR BAY':'Рядом с заливом','NEAR OCEAN':'Рядом с океаном'}
with st.sidebar:
    st.header('Учебные данные')
    st.link_button('Датасет Kaggle',m['dataset_url'])
    st.download_button('Образец CSV',(ROOT/'housing_sample.csv').read_bytes(),'educational_housing_sample.csv','text/csv')
    st.write('Контекст обязателен: значения района, исторические доллары, цены сверху ограничены исходным датасетом.')
manual,upload,report=st.tabs(['Параметры района','Загрузка CSV','Как устроен каскад'])

def show(frame,source):
    try:
        x=validate(frame)
        outside=[c for c,r in m['training_ranges'].items() if ((x[c]<r['min'])|(x[c]>r['max'])).any()]
        if outside: st.warning('За пределами обучающего диапазона: '+', '.join(outside)+'. Надёжность не гарантируется.')
        result=predict(x)
        st.subheader('Оценка сохранённого каскада')
        if len(result)==1:
            st.metric('Историческая медианная стоимость района',f"${result.estimated_1990_usd.iloc[0]:,.0f}")
            st.write('Модель:',result.selected_model.iloc[0])
        st.dataframe(result,width='stretch')
        st.bar_chart(result.estimated_1990_usd)
        st.download_button('Скачать прогноз',result.to_csv(index=False).encode(),'educational_housing_predictions.csv','text/csv',key='housing_'+source)
    except ValueError as e: st.error(str(e))

with manual:
    with st.form('housing_input'):
        group=st.selectbox('Близость к океану',list(regions),format_func=regions.get)
        cols=st.columns(2)
        values={}
        for i,col in enumerate(m['numeric_features']):
            with cols[i%2]:
                low=-180. if col=='longitude' else (-90. if col=='latitude' else 0.)
                high=180. if col=='longitude' else (90. if col=='latitude' else 1e7)
                values[col]=st.number_input(labels[col],min_value=low,max_value=high,value=m['training_ranges'][col]['median'],format='%.3f')
        pressed=st.form_submit_button('Рассчитать стоимость')
    if pressed: show(pd.DataFrame([{**values,'ocean_proximity':group}]),'manual')
with upload:
    file=st.file_uploader('CSV до 2 МБ, максимум 10000 строк',type=['csv'])
    st.caption('Используйте названия из образца. Пропуски допустимы только в total_bedrooms и заполняются сохранённой train-медианой.')
    if file is not None:
        try:
            if file.size>2*1024*1024: raise ValueError('Размер файла превышает 2 МБ.')
            text=file.getvalue().decode('utf-8-sig')
            names=next(csv.reader(io.StringIO(text)),[])
            if len(names)!=len(set(names)): raise ValueError('Повторяющиеся имена столбцов.')
            show(pd.read_csv(io.StringIO(text),nrows=10001),'csv')
        except (ValueError,UnicodeError,pd.errors.ParserError) as e: st.error(str(e))
with report:
    st.subheader('Общая модель и специалисты')
    st.write('Общая модель: Random Forest, 120 деревьев. Специалисты: HistGradientBoosting по четырём крупным регионам. Для ISLAND всего 5 наблюдений — используется общий прогноз без отдельного эксперта.')
    st.dataframe(pd.read_csv(ROOT/'artifacts/housing/validation_routes.csv'),width='stretch')
    st.write('Разбиение train/validation/test:',m['split_sizes'],'; seed=42; стратификация по ocean_proximity. Гейт выбирается только по validation, затем фиксируется до test.')
    st.dataframe(pd.DataFrame({'Общая модель':m['test_global'],'Каскад':m['test_cascade']}).T,width='stretch')
    st.write('Случайный test не доказывает переносимость между районами. Цель цензурирована на 500001 USD; это ограничение источника. Исторический набор нельзя использовать для актуальной оценки или финансовых решений.')
st.caption('Учебная практика 11 · не для production · загруженные CSV обрабатываются в памяти')
