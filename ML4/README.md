# Supervised Learning: Classification From Scratch 

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![NumPy](https://img.shields.io/badge/Math-NumPy-013243.svg?logo=numpy)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E.svg?logo=scikit-learn)
![Machine Learning](https://img.shields.io/badge/ML-From_Scratch-success.svg)

## О проекте (About the Project)
Этот репозиторий посвящен глубокому изучению алгоритмов бинарной классификации. В рамках проекта решена реальная бизнес-задача с Kaggle ("Don’t Get Kicked!") — предсказание того, окажется ли купленный на аукционе автомобиль неудачным приобретением ("lemon car" / `IsBadBuy`).

Главная ценность проекта заключается в том, что **базовые алгоритмы машинного обучения и метрики качества написаны с нуля (from scratch)** с использованием математики и `NumPy`.

---

## Технологический стек
* **Data Manipulation & Math:** `numpy`, `pandas`
* **Machine Learning:** Custom Algorithms (LR, KNN, NB), `scikit-learn` (для сравнения и энкодинга)
* **Metrics:** Custom Gini, ROC AUC, Precision, Recall, F1, PR AUC

---

## Ключевые этапы и достижения (Key Highlights)

### 1. ML Algorithms "Under the Hood" (Алгоритмы с нуля)
Вместо импорта готовых black-box решений реализованы собственные классы (с методами `fit`, `predict`, `predict_proba`) для:
* **Logistic Regression:** С математическим расчетом градиента функции потерь (Negative Log Likelihood) и обновлением весов через стохастический градиентный спуск (SGD).
* **Naive Bayes (Наивный Байес):** Вероятностный классификатор на основе теоремы Байеса.
* **K-Nearest Neighbors (KNN):** Непараметрический алгоритм классификации.
*Все кастомные реализации были протестированы и сверены с эталонными моделями из `scikit-learn`, показав аналогичное качество (Gini > 0.15).*

### 2. Time-Based Validation (Временная валидация)
* В отличие от стандартного случайного разбиения, реализован **сплит по времени (Time-based split)** на основе даты покупки (`PurchDate`). Это имитирует реальные условия production: обучение на прошлом, валидация на недавнем, тест на будущем.
* Тщательный контроль утечек данных (Data Leakage): энкодеры (LabelEncoder, OHE) и скейлеры обучались строго на тренировочной выборке.

### 3. Feature Engineering & Selection
* Созданы нелинейные признаки (fractions) и признаки на основе группировок (Target/Mean Encoding: `groupby('category')['continuous'].mean()`), что существенно повысило качество модели.
* Проведен отбор признаков: ручной анализ коэффициентов логистической регрессии vs. автоматический отбор через **L1-регуляризацию (Lasso)**.

### 4. Метрики с нуля и Бизнес-логика (Metrics & Evaluation)
* Написаны собственные функции для расчета **ROC AUC** и **Gini Score** (`2 * ROC AUC - 1`).
* Реализован расчет **Precision, Recall, F1-score и PR AUC**.
* Проведен бизнес-анализ: обоснован выбор метрики (Precision vs Recall) с точки зрения финансовой выгоды дилера при выявлении "лимонных" автомобилей.