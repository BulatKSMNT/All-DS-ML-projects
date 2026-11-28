# Attention Mechanisms: Character-Level Name Translation

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/DL-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Attention%20%7C%20Transformer-4C8CBF)

## О проекте (About the Project)

Посимвольный перевод имён из латиницы в кириллицу.
Сравниваются GRU encoder-decoder, собственные single-head и multi-head attention,
разные способы кодирования позиций и Transformer.

Ноутбук: [`src/ML11_attention.ipynb`](./src/ML11_attention.ipynb).

## Технологический стек

- **Deep Learning:** `torch`, GRU, Embedding, Dataset, DataLoader.
- **Attention:** собственные scaled dot-product и multi-head attention с тремя головами.
- **Transformer:** встроенные TransformerEncoder и TransformerDecoder.
- **Data & Visualization:** `numpy`, `pandas`, `scikit-learn`, `matplotlib`.
- **Metrics:** посимвольная Perplexity, Exact Match, сглаженный посимвольный BLEU.

## Ключевые этапы и достижения (Key Highlights)

### 1. Подготовка последовательностей

Общий набор из 6780 пар имён разбивается на train/validation/test в отношении
80/10/10. Словари строятся по train; предусмотрены PAD, SOS, EOS и UNK.
Батчи дополняются, паддинг исключается из loss и маскируется в attention.

### 2. GRU и кодирование позиций

Обучаются отдельные GRU-энкодеры без дополнительного кодирования позиций,
с синусоидальными и с обучаемыми позиционными векторами.
Во время обучения переводчиков соответствующий энкодер заморожен.

### 3. Attention с нуля

Базовый декодер получает последнее состояние энкодера.
Внимание использует все выходы энкодера: вычисляет Q, K, V,
маскированные веса softmax и контекст. Трёхголовый вариант объединяет
контексты отдельных подпространств. Строятся карты внимания.

### 4. Оценка, сохранение и Transformer

Лучшая эпоха восстанавливается по validation loss перед оценкой test.
Ноутбук сохраняет веса, словари и параметры multi-head модели в pickle,
проверяет восстановление и создаёт CSV с прогнозами.
Дополнительно обучается Transformer и сравнивается посимвольный BLEU.

## Результаты сохранённого запуска

| Модель | Test Perplexity | Exact Match |
|---|---:|---:|
| GRU без attention и позиционных векторов | 4.249 | 2.2% |
| Single-head без позиционных векторов | 1.456 | 52.7% |
| Single-head + синусоидальные позиции | 1.449 | 54.9% |
| Multi-head, 3 головы + синусоидальные позиции | 1.394 | 58.0% |
| Transformer | 1.318 | 60.6% |

Средний сглаженный посимвольный BLEU: **0.8106** для multi-head
и **0.8347** для Transformer. Все результаты относятся к одному разбиению
с `random_state=42`; устойчивость различий по нескольким seed не проверялась.

## Данные и запуск

Поместите `baby_names.csv` из исходного учебного задания в `ML11/datasets/`.
Формат: разделитель `;`, кодировка UTF-8 с BOM.
Данные и готовые веса в репозиторий не включены.

Из корня репозитория, в активированном окружении:

```bash
python -m pip install jupyter torch numpy pandas scikit-learn matplotlib
cd ML11
jupyter notebook src/ML11_attention.ipynb
```

Выполняйте ячейки по порядку. В процессе создаются
`src/multihead_translation.pkl` и `src/test_predictions.csv`.
Для работы этих артефактов отдельно от ноутбука нужны определения классов из него.
