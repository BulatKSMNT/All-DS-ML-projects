# Data Science & Machine Learning

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-from_scratch-013243?style=flat-square&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-model_validation-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-neural_networks-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=flat-square&logo=jupyter&logoColor=white)

Коллекция учебных и исследовательских проектов по машинному обучению.

Основной фокус репозитория — реализация классических ML-алгоритмов
с использованием **Python** и **NumPy**, изучение их внутренней логики
и сравнение с реализациями из специализированных библиотек.

Рассматриваются задачи регрессии, классификации, валидации,
кластеризации, снижения размерности, ансамблевого обучения
и построения нейронных сетей. Практические проекты расширяют коллекцию
анализом текстов, прогнозом оттока, рекомендательными системами,
компьютерным зрением, механизмами внимания и генеративными моделями.

> Репозиторий содержит учебные реализации. Собственные алгоритмы предназначены
> для изучения математических принципов и не заменяют оптимизированные
> production-реализации из scikit-learn, CatBoost, LightGBM или PyTorch.

## Что демонстрирует репозиторий

- построение полного экспериментального ML-пайплайна;
- исследовательский анализ и подготовку данных;
- реализацию алгоритмов через NumPy;
- использование объектно-ориентированного подхода;
- разработку интерфейсов `fit`, `predict` и `predict_proba`;
- расчёт и интерпретацию метрик качества;
- работу с различными стратегиями валидации;
- предотвращение утечек данных;
- подбор гиперпараметров;
- сравнение собственных и библиотечных моделей;
- работу с PyTorch, TensorFlow и автоматическим дифференцированием;
- обработку текстов и построение рекомендательных систем;
- обучение CNN и применение transfer learning;
- реализацию attention и исследование генеративных моделей.

## Структура

```text
All-DS-ML-projects/
├── ML1/             # введение в ML и задача регрессии
├── ML2/             # линейные модели и регуляризация
├── ML3/             # валидация и подбор гиперпараметров
├── ML4/             # алгоритмы классификации
├── ML5/             # деревья решений и ансамбли
├── ML6/             # снижение размерности
├── ML7/             # кластеризация
├── ML8/             # нейронная сеть и backpropagation
├── ML9/             # свёрточные сети и классификация жестов
├── ML11/            # attention и посимвольный перевод имён
├── ML12/            # VAE, GAN и диффузионная генерация
├── ML_extra_Torch/  # основы PyTorch
├── DS1/             # анализ тональности твитов
├── DS2/             # прогноз оттока клиентов банка
├── DS3/             # музыкальные рекомендации MySpotify
└── README.md
```

Материалы по Python, SQL, pandas и основам обработки данных вынесены
в отдельный репозиторий:

[`python-data-toolkit`](https://github.com/BulatKSMNT/python-data-toolkit)

## Карта проектов

| Модуль | Тема | Основные инструменты |
|---|---|---|
| [ML1](./ML1) | Регрессия и базовый ML-пайплайн | pandas, scikit-learn |
| [ML2](./ML2) | Линейные модели и регуляризация | NumPy |
| [ML3](./ML3) | Валидация и подбор гиперпараметров | scikit-learn, Optuna, SHAP |
| [ML4](./ML4) | Алгоритмы классификации | NumPy, pandas |
| [ML5](./ML5) | Деревья и ансамбли | NumPy, CatBoost, LightGBM, XGBoost |
| [ML6](./ML6) | Снижение размерности | SVD, t-SNE, UMAP |
| [ML7](./ML7) | Кластеризация | K-Means, DBSCAN |
| [ML8](./ML8) | Нейронные сети с нуля | NumPy |
| [ML9](./ML9) | Классификация изображений жестов | PyTorch, timm, OpenCV, Albumentations |
| [ML11](./ML11) | Attention и посимвольный перевод | GRU, single-/multi-head attention, Transformer |
| [ML12](./ML12) | Генеративные модели | VAE, GAN, GRL, DDPM, MNIST |
| [ML extra](./ML_extra_Torch) | Основы PyTorch | PyTorch |
| [DS1](./DS1) | Анализ тональности твитов | NLTK, TF-IDF, Naive Bayes, LogisticRegression |
| [DS2](./DS2) | Прогноз оттока клиентов | Random Forest, Keras, TensorFlow, NumPy |
| [DS3](./DS3) | Музыкальные рекомендации | SciPy sparse, Word2Vec, user-user, item-item |

## Проекты

### ML1 — Machine Learning Foundations

Каталог: [`ML1`](./ML1)

Базовый ML-пайплайн для задачи регрессии:

- исследовательский анализ данных;
- анализ распределений;
- обработка выбросов;
- подготовка признаков;
- разделение данных;
- обучение линейной регрессии и дерева решений;
- расчёт и сравнение метрик качества.

Цель модуля — показать последовательность работы от исходных данных
до оценки обученной модели.

### ML2 — Linear Models and Regularization

Каталог: [`ML2`](./ML2)

Изучение линейных моделей и методов регуляризации.

Основные темы:

- градиентный и стохастический градиентный спуск;
- масштабирование признаков;
- линейная регрессия;
- L1-регуляризация;
- L2-регуляризация;
- ElasticNet;
- реализация алгоритмов с помощью NumPy;
- сравнение с библиотечными реализациями.

### ML3 — Validation and Hyperparameter Tuning

Каталог: [`ML3`](./ML3)

Методы корректной оценки качества моделей:

- классическая кросс-валидация;
- временные разбиения;
- групповые разбиения;
- предотвращение data leakage;
- permutation importance;
- интерпретация модели через SHAP;
- Grid Search;
- подбор гиперпараметров с использованием Optuna.

### ML4 — Classification From Scratch

Каталог: [`ML4`](./ML4)

Реализация алгоритмов бинарной классификации:

- логистическая регрессия;
- K-Nearest Neighbors;
- Naive Bayes;
- интерфейсы `fit`, `predict` и `predict_proba`;
- Precision;
- Recall;
- F1;
- ROC AUC;
- PR AUC;
- Gini.

Собственные реализации используются для изучения внутренней логики
алгоритмов и сравниваются с библиотечными аналогами.

### ML5 — Tree-Based Models and Ensembles

Каталог: [`ML5`](./ML5)

Изучение древовидных моделей:

- построение узлов и правил разделения;
- критерии Gini, entropy и variance;
- Decision Tree;
- Random Forest;
- Extra Trees;
- Gradient Boosting;
- сравнение с CatBoost, LightGBM и XGBoost.

### ML6 — Dimensionality Reduction

Каталог: [`ML6`](./ML6)

Методы снижения размерности и представления данных:

- матричное разложение;
- Singular Value Decomposition;
- сжатие изображений;
- выделение компонентов данных;
- работа с разреженными матрицами;
- t-SNE;
- UMAP.

### ML7 — Clustering

Каталог: [`ML7`](./ML7)

Алгоритмы обучения без учителя:

- K-Means;
- DBSCAN;
- выбор количества кластеров;
- Elbow Method;
- Silhouette Score;
- анализ структуры кластеров;
- использование кластерных признаков в последующих моделях.

### ML8 — Neural Network From Scratch

Каталог: [`ML8`](./ML8)

Реализация многослойной нейронной сети с помощью NumPy:

- линейные слои;
- функции активации;
- forward pass;
- backpropagation;
- chain rule;
- функции потерь;
- обновление весов;
- оптимизатор Adam;
- цикл обучения и оценка качества.

Цель проекта — разобраться в базовых механизмах обучения нейронных сетей
без использования готового deep learning framework.

### ML9 — Convolutional Networks and Transfer Learning

Каталог: [`ML9`](./ML9) · Ноутбук: [`ml9.ipynb`](./ML9/src/ml9.ipynb)

Классификация изображений жестов:

- собственный Dataset и загрузка изображений через OpenCV;
- LeNet с нуля и предобученная ResNet18 через timm;
- Albumentations, MixUp и CutMix;
- train/validation loop и многоклассовый ROC-AUC;
- Test-Time Augmentation.

В сохранённом ноутбуке есть ошибка отсутствующего `data/Train.csv`.
Для повторного запуска нужны данные; достижение целевого качества текущими
сохранёнными выводами не подтверждается.

### ML11 — Attention and Character-Level Translation

Каталог: [`ML11`](./ML11) · Ноутбук: [`ML11_attention.ipynb`](./ML11/src/ML11_attention.ipynb)

Посимвольный перевод имён из латиницы в кириллицу:

- GRU encoder-decoder;
- собственные single-head и multi-head attention с тремя головами;
- синусоидальное и обучаемое кодирование позиций;
- маски паддинга, ранняя остановка и карты внимания;
- Perplexity, Exact Match и посимвольный BLEU;
- сравнение с Transformer и сохранение multi-head модели.

### ML12 — Generative Models

Каталог: [`ML12`](./ML12) · Ноутбук: [`ML12_generative.ipynb`](./ML12/src/ML12_generative.ipynb)

Генерация цифр MNIST:

- вывод ELBO и VAE с репараметризацией;
- Conditional VAE;
- GAN и Conditional GAN;
- собственный Gradient Reversal Layer и проверка градиентов;
- DDPM с компактной U-Net, временными эмбеддингами и EMA;
- анализ латентного пространства, визуальные сетки и оценка генерации.

Расстояние Фреше считается в признаках собственного классификатора MNIST.
Это не стандартный Inception FID; контрольная точка GRL выбирается по validation.

### ML Extra — PyTorch Foundations

Каталог: [`ML_extra_Torch`](./ML_extra_Torch)

Дополнительные задания по работе с PyTorch:

- создание и преобразование тензоров;
- автоматическое дифференцирование;
- `nn.Module`;
- `Dataset` и `DataLoader`;
- построение MLP;
- Batch Normalization;
- Dropout;
- собственный train/validation loop;
- оценка модели через classification metrics.

### DS1 — Tweet Sentiment Analysis

Каталог: [`DS1`](./DS1) · Ноутбук: [`tweets.ipynb`](./DS1/src/tweets.ipynb)

Анализ тональности твитов:

- очистка дубликатов и противоречивых меток;
- токенизация и стемминг Портера;
- binary/count bag of words и TF-IDF;
- сравнение Naive Bayes и LogisticRegression;
- поиск 10 похожих пар для каждого представления.

В сохранённом запуске стемминг + TF-IDF + LogisticRegression дали
Test Accuracy **0.8850**. Результат относится к конкретному учебному архиву.

### DS2 — Bank Customer Churn

Каталог: [`DS2`](./DS2) · Ноутбук: [`churn.ipynb`](./DS2/src/churn.ipynb)

Прогноз оттока клиентов банка:

- обработка пропусков, категорий и числовых признаков;
- DummyClassifier и Random Forest как baseline;
- MLPClassifier, Keras и прямой проход на базовых операциях TensorFlow;
- NumPy-нейросеть с ручным backpropagation и Adam;
- проверка градиентов и сравнение Accuracy / ROC-AUC;
- формирование submission с вероятностями оттока.

Локальный ROC-AUC выбранной Keras-модели — **0.81601**.
Достижение порога внешнего проверяющего 0.8183 не подтверждено.

### DS3 — MySpotify Recommendation Systems

Каталог: [`DS3`](./DS3) · Ноутбук: [`my_spotify.ipynb`](./DS3/src/my_spotify.ipynb)

Музыкальные рекомендации:

- общий топ и рейтинги по жанрам;
- тематические подборки по частотам слов и Word2Vec;
- разреженная user-item матрица;
- user-user и item-item совместная фильтрация;
- исключение известных треков и обработка новых пользователей;
- оценка Precision@10 с удалением отложенных взаимодействий из train.

В сохранённом эксперименте Precision@10: popularity — **0.0812**,
user-user — **0.2690**, item-item — **0.2906**. Оценка проведена на 500 активных
пользователях подвыборки из первых 50 000 пользователей.
Реализация рекомендателей находится в [`my_spotify.py`](./DS3/src/my_spotify.py).

## Используемые технологии

### Data processing

```text
Python, pandas, NumPy, SciPy sparse
```

### Machine Learning

```text
scikit-learn, CatBoost, LightGBM, XGBoost
```

### Model analysis

```text
SHAP, Optuna
```

### Deep Learning

```text
PyTorch, torchvision, TensorFlow, Keras
```

### NLP, Recommendation and Computer Vision

```text
NLTK, Gensim / Word2Vec, OpenCV, Albumentations, timm
```

### Visualization

```text
Matplotlib, Seaborn
```

### Development environment

```text
Jupyter Notebook
```

## Запуск

### 1. Клонируйте репозиторий

```bash
git clone https://github.com/BulatKSMNT/All-DS-ML-projects.git
cd All-DS-ML-projects
```

### 2. Создайте виртуальное окружение

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Установите зависимости

Общего файла `requirements.txt` пока нет. Установите Jupyter:

```bash
python -m pip install jupyter
```

Зависимости для DS1–DS3, ML9, ML11 и ML12 перечислены вместе с командами
установки в README соответствующих каталогов. Для остальных модулей
ориентируйтесь на их README и импорты в notebook.

### 4. Запустите Jupyter

```bash
jupyter notebook
```

Выберите каталог проекта и откройте соответствующий notebook.

В DS1–DS3, ML9, ML11 и ML12 ноутбуки лежат в `src/`, чтобы сохранить
ожидаемые ими пути к данным и результатам. Сначала подготовьте данные
по README модуля. Для ML9 запускайте Jupyter из `ML9/src/`, поскольку
его путь `data/` отсчитывается от рабочей папки ядра.

## Данные

В проектах используются открытые и учебные наборы данных.

Крупные датасеты могут отсутствовать в Git-репозитории. В таком случае
информация о получении данных должна быть приведена в `README.md`
соответствующего модуля.

Для новых проектов:

| Модуль | Необходимые данные |
|---|---|
| DS1 | Учебный `p00_tweets.zip` в `DS1/datasets/` или три CSV в `DS1/data/` |
| DS2 | Учебный `p01_bank_data.zip` в `DS2/datasets/` или train/test CSV в `DS2/data/` |
| DS3 | Каталог, история прослушиваний, жанры и musiXmatch в `DS3/datasets/` |
| ML9 | `Train.csv` и `images/` в `ML9/src/data/` |
| ML11 | Учебный `baby_names.csv` в `ML11/datasets/` |
| ML12 | MNIST автоматически загружается через torchvision в `ML12/src/data/` |

Учебные архивы, датасеты, готовые веса и submission-файлы в составе
этих шести модулей не поставляются. Форматы и ожидаемые имена файлов
указаны в README каждого проекта. Упоминания `git lfs pull` внутри
исходных ноутбуков относятся к учебным репозиториям, где хранились данные;
в этой коллекции данные нужно подготовить отдельно.

Численные результаты в новых описаниях взяты из сохранённых выводов notebook;
добавление проектов не сопровождалось повторным обучением моделей.

Не рекомендуется добавлять в Git:

- крупные CSV-файлы;
- обученные модели большого размера;
- кеш библиотек;
- секреты и API-ключи;
- временные результаты выполнения notebook.

## Ограничения

- проекты реализованы преимущественно в Jupyter Notebook;
- модули не объединены в единый Python-пакет;
- собственные ML-алгоритмы являются учебными реализациями;
- производительность не сравнивается с низкоуровневыми реализациями библиотек;
- общий автоматизированный запуск notebook пока не настроен;
- CI/CD отсутствует;
- часть проектов требует внешних датасетов;
- результаты могут зависеть от версии библиотек и `random_state`.


## Связанный репозиторий

Учебные проекты по Python, SQL, Unix и обработке данных:

[`python-data-toolkit`](https://github.com/BulatKSMNT/python-data-toolkit)

## Автор

**Булат Хатыпов**



- GitHub: [BulatKSMNT](https://github.com/BulatKSMNT)
- Telegram: [@khat911](https://t.me/khat911)
