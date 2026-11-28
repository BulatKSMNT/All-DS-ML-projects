# Computer Vision: CNNs, Transfer Learning & Augmentation

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/DL-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/CV-OpenCV-5C3EE8?logo=opencv)

## О проекте (About the Project)

Классификация изображений жестов с помощью свёрточных нейросетей.
В ноутбуке реализованы обучение LeNet с нуля и дообучение предобученной
ResNet18, а также аугментации на этапе обучения и предсказания.

Ноутбук: [`src/ml9.ipynb`](./src/ml9.ipynb).

## Технологический стек

- **Deep Learning:** `torch`, `timm`, LeNet, ResNet18, Adam, CrossEntropyLoss.
- **Image Processing:** `opencv-python`, `albumentations`, ToTensorV2.
- **Data Processing:** `pandas`, `numpy`, `scikit-learn`.
- **Metrics & Visualization:** многоклассовый ROC-AUC (one-vs-rest), `matplotlib`, `tqdm`.

## Ключевые этапы и достижения (Key Highlights)

### 1. Подготовка данных и Dataset

Изображения сопоставляются со строками `Train.csv` по идентификаторам `img_IDS`.
Записи без найденных изображений и дубликаты удаляются, метки кодируются числами.
На validation выделяется 33% данных со стратификацией по классу.
Собственный GestureDataset читает изображения OpenCV и переводит BGR в RGB.

### 2. Аугментации

Albumentations выполняет resize до 224×224, отражение, аффинные преобразования,
изменение цвета и нормализацию. Отдельно реализованы MixUp и CutMix,
которые смешивают изображения и соответствующие слагаемые функции потерь.

### 3. LeNet и Transfer Learning

LeNet обучается с нуля, а ResNet18 загружается через `timm` с предобученными
весами и новой классификационной головой. Реализован общий train/validation loop
с CrossEntropyLoss, Adam, графиками train loss и validation ROC-AUC.

### 4. Test-Time Augmentation

При оценке ResNet18 усредняются вероятности для исходного изображения
и его горизонтального отражения; затем повторно рассчитывается ROC-AUC.

## Состояние сохранённого ноутбука

В исходном ноутбуке сохранена ошибка **FileNotFoundError: `data/Train.csv`**
в ячейке загрузки. Поэтому сохранённые выводы не подтверждают успешное
выполнение всех ячеек текущей версии и достижение целевого качества.
Для повторного запуска сначала подготовьте данные; ноутбук перенесён без изменений.

## Данные и запуск

Нужен набор Zindi gesture из исходного учебного задания.
В рабочей папке `ML9/src/` подготовьте:

```text
data/
├── Train.csv       # столбцы img_IDS и Label
└── images/         # изображения; допустимы вложенные папки
```

Идентификаторы в `img_IDS` должны совпадать с именами файлов без расширения.
Датасет в репозиторий не включён. Предобученные веса ResNet18 загружаются
при первом запуске через `timm`.

Из корня репозитория, в активированном окружении:

```bash
python -m pip install jupyter torch torchvision timm opencv-python albumentations numpy pandas scikit-learn matplotlib tqdm
cd ML9/src
jupyter notebook ml9.ipynb
```

Для этого ноутбука рабочая папка ядра — `ML9/src/`: путь `data/` относительный.
При наличии CUDA код выбирает GPU автоматически.
