# Deep Learning Foundations: PyTorch & MLP

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/DL-PyTorch-EE4C2C.svg?logo=pytorch)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E.svg?logo=scikit-learn)
![DataViz](https://img.shields.io/badge/DataViz-Matplotlib%20%7C%20Seaborn-ff69b4.svg)

## О проекте (About the Project)
* **О чем проект:** Глубокое погружение в экосистему PyTorch: от низкоуровневых тензорных вычислений и работы с градиентами (Autograd) до построения полноценного пайплайна обучения многослойного перцептрона (MLP) для задачи бинарной классификации.
* **Технологии и инструменты:** Python, PyTorch (`nn.Module`, `optim`, `DataLoader`), Pandas, Scikit-Learn, Matplotlib, Seaborn.
* **Чему научил проект:** Проводить манипуляции с тензорами, понимать "подкапотку" градиентов (косинусное сходство направлений, кастомные функции активации), проектировать архитектуру нейросетей (с BatchNorm и Dropout для борьбы с переобучением), писать собственные циклы обучения (Train/Val loops) и оценивать качество глубоких моделей с помощью матрицы ошибок (Confusion Matrix).

---

## Технологический стек
* **Deep Learning Framework:** `PyTorch` (Autograd, `nn.Module`, `torch.utils.data`)
* **Data Processing:** `pandas`, `numpy`, `scikit-learn` (StandardScaler, One-Hot Encoding)
* **Metrics & Evaluation:** Accuracy, Precision, Recall, Confusion Matrix
* **Visualization:** `matplotlib`, `seaborn`

---

## Ключевые этапы и достижения 

### 1. Математика тензоров и Autograd (Lab 2)
Освоены базовые и продвинутые механизмы PyTorch под капотом:
* **Тензорные операции:** Нормализация, работа с диагональными матрицами, скалярные и матричные умножения, транспонирование.
* **Custom Activation Functions:** Написана собственная математическая реализация функции активации **Leaky ReLU** для решения "проблемы умирающих нейронов" (Dying ReLU).
* **Autograd:** Изучен механизм автоматического дифференцирования (`requires_grad=True`). Вычислены градиенты сложных функций и проведена оценка их направленности с помощью метрики **косинусного сходства (Cosine Similarity)**.

### 2. Построение Deep Learning пайплайна (Lab 3)
Решена задача бинарной классификации (выживаемость на Титанике) с помощью полноценного пайплайна на PyTorch:
* **Data Preparation:** Очистка данных, заполнение пропусков (Imputation), OHE и нормализация. Создан кастомный `Dataset` и настроен `DataLoader` для генерации батчей (Batching).
* **Network Architecture:** Спроектирован класс `MLPClassifier`, унаследованный от `nn.Module`. Архитектура включает скрытые слои (`Linear`), нормализацию батчей (`BatchNorm1d`) и `Dropout` (0.3) для регуляризации.
* **Loss & Optimizer:** Использована функция потерь `BCEWithLogitsLoss` (для вычислительной стабильности) и оптимизатор **Adam** с weight decay (L2-регуляризация).
* **Train Loop:** Написан классический цикл обучения (эпохи, батчи, `zero_grad`, `backward`, `step`) с одновременным замером метрик на валидационной выборке.

### 3. Визуализация и оценка качества (Evaluation)
* Построены графики функций потерь (Train/Val Loss) и точности (Accuracy) по эпохам для мониторинга процесса обучения.
* Рассчитаны финальные бизнес-метрики: **Accuracy, Precision, Recall**.
* Построена визуальная Матрица ошибок (Confusion Matrix) с использованием `seaborn` для анализа соотношения False Positives и False Negatives.