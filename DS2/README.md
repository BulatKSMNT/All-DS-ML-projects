# Bank Customer Churn: Neural Networks & NumPy Backpropagation

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/Math-NumPy-013243?logo=numpy)
![TensorFlow](https://img.shields.io/badge/DL-TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E?logo=scikit-learn)

## О проекте (About the Project)

Прогноз оттока клиентов банка по табличным данным. На одной задаче сравниваются
наивный прогноз, Random Forest и четыре реализации многослойной нейросети:
scikit-learn, Keras, базовые операции TensorFlow и NumPy.

Ноутбук: [`src/churn.ipynb`](./src/churn.ipynb).

## Технологический стек

- **Math & Core:** Python, `numpy`, собственный backpropagation и Adam.
- **Data Processing:** `pandas`, ColumnTransformer, SimpleImputer, OneHotEncoder,
  QuantileTransformer, StandardScaler.
- **Machine Learning:** `scikit-learn`, GridSearchCV, RandomForestClassifier, MLPClassifier.
- **Deep Learning:** `tensorflow`, Keras, GradientTape.
- **Metrics & Evaluation:** Accuracy, ROC-AUC, проверка градиентов NumPy через TensorFlow.

## Ключевые этапы и достижения (Key Highlights)

### 1. Разбиение и подготовка признаков

20% размеченных данных выделяются для итоговой локальной оценки.
Внутри оставшихся 80% создаётся отдельная проверочная часть для выбора параметров.
Идентификатор исключается из признаков; числовые пропуски заполняются медианами,
категории кодируются one-hot, редкие значения объединяются.

### 2. Baseline и библиотечные нейросети

DummyClassifier и Random Forest служат точками сравнения.
Для MLPClassifier и Keras сравниваются архитектуры; в Keras также подбирается
Dropout и используется ранняя остановка. Основная метрика — ROC-AUC,
поскольку классы несбалансированы.

### 3. TensorFlow и NumPy без готовых слоёв

В TensorFlow прямой проход задаётся матричными операциями над `tf.Variable`,
градиенты вычисляются через GradientTape. NumPy-модель самостоятельно выполняет
прямой и обратный проходы, Dropout и Adam. Выходы и градиенты двух реализаций
сверяются при одинаковых весах на небольшом батче без Dropout.

### 4. Финальный прогноз

Выбранная по внутренней проверке нейросеть переобучается на всех размеченных данных.
Ноутбук формирует `src/submission.csv` с вероятностями оттока в столбце `TARGET`
и исходным порядком `ID`.

## Результаты сохранённого запуска

Результаты на одинаковых отложенных 20%:

| Модель | Accuracy | ROC-AUC |
|---|---:|---:|
| Random Forest | 0.91907 | 0.82037 |
| Keras MLP | 0.89555 | 0.81601 |
| TensorFlow / GradientTape | 0.90184 | 0.81479 |
| NumPy / ручной backpropagation | 0.89969 | 0.81432 |
| MLPClassifier | 0.91785 | 0.80894 |
| DummyClassifier | 0.91856 | 0.50000 |

Для финального прогноза выбрана Keras-модель по внутреннему ROC-AUC.
Её локальный ROC-AUC **0.81601** ниже ориентира 0.8183; прохождение порога
на внешнем тесте автоматического проверяющего **не подтверждено**.

## Данные и запуск

Нужен учебный архив `p01_bank_data.zip` в `DS2/datasets/`.
Вместо него можно положить `bank_data_train.csv` и `bank_data_test.csv`
в `DS2/data/`; папку `DS2/datasets/` также создайте для определения корня проекта.
Данные и готовый submission в репозиторий не включены.

Из корня репозитория, в активированном окружении:

```bash
python -m pip install jupyter numpy pandas scikit-learn tensorflow threadpoolctl
cd DS2
mkdir -p datasets
jupyter notebook src/churn.ipynb
```

Выполняйте ячейки по порядку. Архив распаковывается автоматически,
а `submission.csv` создаётся после финального обучения.
