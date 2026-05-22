import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("internet_service_churn.csv")

print("-"*60)
print(f"Строк: {df.shape[0]}, Колонок: {df.shape[1]}")
print("-"*60)

print("-"*60)
print("Первые 5 строк:")
print(df.head())
print("-"*60)

print("-"*60)
print("Тип данных:")
print(df.dtypes)
print("-"*60)

print("-"*60)
print("Пропущенные значения:")
print(df.isnull().sum())
print("-"*60)

print("-"*60)
print("Описательная статистика:")
print(df.describe())
print("-"*60)

print("-"*60)
print("Отток:")
print(df['churn'].value_counts())
print(f"\nПроцент оттока: {df['churn'].value_counts(normalize=True)[1]*100:.2f}%")
print("-"*60)


sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 5)

# Распределение целевой переменной
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].pie(df['churn'].value_counts(), labels=['Остались', 'Ушли'], autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], explode=(0, 0.05))
axes[0].set_title('Распределение оттока клиентов')

numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
corr = df[numeric_cols].corr()

sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=axes[1])
axes[1].set_title('Матрица корреляции')

plt.tight_layout()
plt.show()

# Распределение числовых признаков по churn
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

plot_cols = ['subscription_age', 'bill_avg', 'reamining_contract', 
             'service_failure_count', 'download_avg', 'upload_avg']

for ax, col in zip(axes, plot_cols):
    for churn_val, label, color in [(0, 'Остались', '#2ecc71'), (1, 'Ушли', '#e74c3c')]:
        subset = df[df['churn'] == churn_val][col].dropna()
        ax.hist(subset, bins=30, alpha=0.6, label=label, color=color, density=True)
    ax.set_title(f'Распределение: {col}')
    ax.legend()
    
plt.tight_layout()
plt.show()

# Категориальные признаки vs churn
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

cat_cols = ['is_tv_subscriber', 'is_movie_package_subscriber', 'download_over_limit']
titles = ['ТВ-подписчик', 'Подписка на фильмы', 'Превышение лимита']

for ax, col, title in zip(axes, cat_cols, titles):
    ct = pd.crosstab(df[col], df['churn'], normalize='index') * 100
    ct.plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c'])
    ax.set_title(f'{title} vs Отток')
    ax.set_xlabel(title)
    ax.set_ylabel('%')
    ax.legend(['Остались', 'Ушли'])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

plt.tight_layout()
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df_clean = df.copy()

df_clean = df_clean.drop('id', axis=1)

# Обработка пропусков
df_clean['reamining_contract'] = df_clean['download_avg'].fillna(df_clean['download_avg'].median())
df_clean['upload_avg'] = df_clean['upload_avg'].fillna(df_clean['upload_avg'].median())

print("Пропуски после обработки:")
print(df_clean.isnull().sum().sum())

#Удаление выбросов

numeric_cols = ['subscription_age', 'bill_avg', 'download_avg', 'upload_avg']

for col in numeric_cols:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df_clean = df_clean[(df_clean[col] >= lower) & (df_clean[col] <= upper)]

print(f"\nРазмер после удаления выбросов: {df_clean.shape}")

# Разделение на X и y 

X = df_clean.drop('churn', axis=1)
y = df_clean['churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
print(f"Отток в train: {y_train.mean():.2%}, в test: {y_test.mean():.2%}")

# Нормализация 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score

# Функция оценки модели 
def evaluate_model(model, X_train, X_test, y_train, y_test, name):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"\n{name} Results:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"F1-Score: {f1_score(y_test, y_pred):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    #Cross validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
    print(f"\nCross-validation F1 scores: {cv_scores}")
    print(f"Mean CV F1 score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title(f'{name} Confusion Matrix')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    plt.show()

    return model, y_pred

# Модель 1: Логистическая регрессия
lr = LogisticRegression(max_iter=1000, random_state=42)
lr, y_pred_lr = evaluate_model(lr, X_train_scaled, X_test_scaled, y_train, y_test, "Logistic Regression")

# Модель 2: Случайный лес
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf, y_pred_rf = evaluate_model(rf, X_train_scaled, X_test_scaled, y_train, y_test, "Random Forest")

# Модель 3: Gradient Boosting
gb = GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
gb, y_pred_gb = evaluate_model(gb, X_train_scaled, X_test_scaled, y_train, y_test, "Gradient Boosting")

# Feature Importance (Random Forest)

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(data=feature_importance.head(10), x='importance', y='feature', palette='viridis')
plt.title('Top-10 важных признаков (Random Forest)')
plt.xlabel('Importance')
plt.tight_layout()
plt.show()

import joblib 
best_model = gb
joblib.dump(best_model, 'churn_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

with open('feature_names.txt', 'w') as f:
    for col in X.columns:
        f.write(col + '\n')
print("Модель, скейлер и список признаков сохранены!")


