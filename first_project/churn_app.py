import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

@st.cache_resource
def load_model():
    model = joblib.load('churn_model.pkl')
    scaler = joblib.load('scaler.pkl')
    with open('feature_names.txt', 'r') as f:
        features= [line.strip() for line in f.readlines()]
    return model, scaler, features

model, scaler, features = load_model()

# Интерфейс 
st.set_page_config(page_title="Прогноз оттока клиентов", layout="wide")
st.title("Прогноз оттока клиентов")
st.write("Телекоммуникационная компания — предсказание вероятности churn")

# Боковая панель
st.sidebar.header("Параметры клиента")
user_input = {}

user_input['is_tv_subscriber'] = st.sidebar.selectbox("ТВ-подписчик?", [0, 1], format_func=lambda x: "Да" if x == 1 else "Нет")
user_input['is_movie_package_subscriber'] = st.sidebar.selectbox("Подписка на фильмы?", [0, 1], format_func=lambda x: "Да" if x == 1 else "Нет")
user_input['subscription_age'] = st.sidebar.number_input("Возраст подписки (лет):", 0.0, 15.0, 1.0, 0.1)
user_input['bill_avg'] = st.sidebar.number_input("Средний счёт:", 0, 500, 20)
user_input['reamining_contract'] = st.sidebar.number_input("Остаток контракта (лет):", 0.0, 10.0, 0.5, 0.1)
user_input['service_failure_count'] = st.sidebar.number_input("Количество сбоев:", 0, 20, 0)
user_input['download_avg'] = st.sidebar.number_input("Средняя загрузка (Mbps):", 0.0, 500.0, 30.0, 0.1)
user_input['upload_avg'] = st.sidebar.number_input("Средняя отдача (Mbps):", 0.0, 100.0, 5.0, 0.1)
user_input['download_over_limit'] = st.sidebar.selectbox("Превышение лимита?", [0, 1], format_func=lambda x: "Да" if x == 1 else "Нет")

# Предсказание 
input_df = pd.DataFrame([user_input])
input_df = input_df[features]
input_scaled = scaler.transform(input_df)

prediction = model.predict(input_scaled)[0]
probability = model.predict_proba(input_scaled)[0] 

# Результат 
st.header('Результаты прогноза')

col1, col2, col3 = st.columns(3)

with col1:
    if prediction == 1:
        st.error("ВЫСОКАЯ вероятность оттока")
    else:
        st.success("НИЗКАЯ вероятность оттока")

with col2:
    st.metric("Вероятность остаться", f"{probability[0]*100:.1f}%")

with col3:
    st.metric("Вероятность уйти", f"{probability[1]*100:.1f}%")

# Визуализация вероятностей

fig, ax = plt.subplots(figsize=(8, 5))
colors = ['#2ecc71', '#e74c3c']
bars = ax.bar(['Останется', 'Уйдёт'], probability * 100, color=colors)
ax.set_ylabel('Вероятность (%)')
ax.set_ylim(0, 100)
ax.set_title('Прогноз оттока клиента')

for bar, prob in zip(bars, probability * 100):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
            f'{prob:.1f}%', ha='center', fontsize=14, fontweight='bold')

st.pyplot(fig)

# Важность признаков

if hasattr(model, 'feature_importances_'):
    st.subheader("🔍 Важность признаков")
    importance_df = pd.DataFrame({
        'Признак': features,
        'Важность': model.feature_importances_
    }).sort_values('Важность', ascending=False)

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    sns.barplot(data=importance_df.head(10), x='Важность', y='Признак', palette='viridis', ax=ax2)
    ax2.set_title('Top-10 важных признаков')
    st.pyplot(fig2)