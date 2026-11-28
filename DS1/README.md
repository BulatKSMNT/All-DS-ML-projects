# NLP: Tweet Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E?logo=scikit-learn)
![NLTK](https://img.shields.io/badge/NLP-NLTK-154F3C)

## О проекте (About the Project)

Анализ тональности твитов с тремя классами: positive, negative и neutral.
Проект сравнивает способы подготовки и векторизации текста, обучает
классификаторы и находит наиболее похожие пары документов.

Ноутбук: [`src/tweets.ipynb`](./src/tweets.ipynb).

## Технологический стек

- **Data Processing:** Python, `pandas`, `numpy`.
- **NLP:** `nltk` (PorterStemmer), CountVectorizer, TfidfVectorizer.
- **Machine Learning:** `scikit-learn`, MultinomialNB, LogisticRegression, Pipeline.
- **Metrics & Evaluation:** Accuracy, Classification Report, Confusion Matrix, Cosine Similarity.

## Ключевые этапы и достижения (Key Highlights)

### 1. Подготовка данных без утечки

Удаляются пустые записи, дубликаты и тексты с противоречивыми метками.
20% очищенных документов откладываются для теста; внутри train выделяется
валидация. Словарь и IDF обучаются только на соответствующей обучающей части.

### 2. Шесть представлений текста

Сравниваются токенизация и стемминг Портера, каждый с тремя вариантами признаков:
binary bag of words, частоты слов и TF-IDF. Стоп-слова сохраняются,
чтобы не удалять отрицания.

### 3. Выбор классификатора

Multinomial Naive Bayes и логистическая регрессия сравниваются на всех шести
представлениях: всего 12 комбинаций. Победитель по validation Accuracy
переобучается на train и оценивается на отложенном test.

### 4. Поиск похожих твитов

Для каждого представления выводятся 10 пар с наибольшим косинусным сходством.
Сравнения текста с самим собой и обратные повторы пар исключаются.

## Результаты сохранённого запуска

Лучшая комбинация — **стемминг + TF-IDF + LogisticRegression**.
Validation Accuracy — **0.8834**, Test Accuracy — **0.8850**
на 687 документах, выше учебного ориентира 0.832.

Оценка относится к конкретному архиву: в текстах встречаются явные маркеры
тональности, а неэкранированные запятые могут разбивать твиты на фрагменты.
Качество на произвольных новых твитах отдельно не проверялось.

## Данные и запуск

Нужен учебный архив `p00_tweets.zip`, который в этот репозиторий не включён.
Поместите его в `DS1/datasets/`. Альтернатива — три исходных файла
`processedNegative.csv`, `processedNeutral.csv`, `processedPositive.csv`
в `DS1/data/`; папку `DS1/datasets/` также создайте для определения корня проекта.

Из корня репозитория, в активированном окружении:

```bash
python -m pip install jupyter numpy pandas scikit-learn nltk
cd DS1
mkdir -p datasets
jupyter notebook src/tweets.ipynb
```

Выполняйте ячейки по порядку. Архив распаковывается в `DS1/data/` автоматически;
PorterStemmer не требует скачивания дополнительных словарей.
