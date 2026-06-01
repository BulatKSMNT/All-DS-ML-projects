# Tree-Based Models & Ensembles From Scratch 🌲🌳

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![NumPy](https://img.shields.io/badge/Math-NumPy-013243.svg?logo=numpy)
![CatBoost](https://img.shields.io/badge/SOTA-CatBoost-yellow.svg)
![LightGBM](https://img.shields.io/badge/SOTA-LightGBM-blue.svg)
![XGBoost](https://img.shields.io/badge/SOTA-XGBoost-red.svg)

## 📌 О проекте (About the Project)
Деревья решений и градиентный бустинг — это абсолютный индустриальный стандарт для работы с табличными данными (Tabular Data). Этот репозиторий посвящен глубокому изучению архитектуры древовидных моделей. 

Вместо использования готовых библиотек, в проекте **с нуля реализованы ООП-классы для Деревьев Решений (CART), Случайного Леса (Random Forest) и Градиентного Бустинга (GBDT)** с математическим расчетом критериев информативности (Gini, Variance) и антиградиентов. 

Полученные кастомные алгоритмы сравниваются с современными SOTA-фреймворками (LightGBM, CatBoost, XGBoost) на реальной бизнес-задаче с Kaggle — предсказание неудачной покупки автомобиля ("Don’t Get Kicked").

---

## 🛠 Технологический стек
* **Math & Core:** `numpy`, `pandas`
* **Custom ML:** Object-Oriented CART, Random Forest, GBDT, ExtraTrees
* **SOTA Boosting:** `catboost`, `lightgbm`, `xgboost`
* **Validation:** Time-based Splitting, Categorical Encoding

---

## 🚀 Ключевые этапы и достижения (Key Highlights)

### 1. CART & Ensembles "Under the Hood" (Деревья с нуля)
Разработана глубокая ООП-архитектура для древовидных моделей:
* **Класс `Node`:** Хранение данных узла, расчет Gini Impurity (для классификации) и Standard Deviation (для регрессии), рекурсивное создание левых и правых потомков.
* **Decision Tree (CART):** Жадный алгоритм поиска оптимального сплита (best split) для снижения энтропии в узлах.
* **Random Forest (Bagging):** Реализация ансамблирования через бэггинг (сэмплирование данных и усреднение предсказаний множества деревьев) для снижения дисперсии (variance) и борьбы с переобучением.
* **Extra Randomized Trees:** Модификация деревьев с использованием случайных сплитов.

### 2. Custom Gradient Boosting (GBDT с нуля)
Написан собственный алгоритм градиентного бустинга:
* Реализовано пошаговое (аддитивное) обучение ансамбля деревьев.
* Математически выведен и закодирован расчет **антиградиента функции потерь Binary Cross-Entropy**.
* Каждое последующее дерево обучается на ошибки (остатки) предыдущих.

### 3. SOTA Boosting Frameworks (Индустриальные стандарты)
Проведено исследование и тюнинг передовых библиотек градиентного бустинга:
* **CatBoost:** Работа с категориальными фичами под капотом (Smart Target Encoding) и небрежными деревьями (oblivious trees).
* **LightGBM:** Настройка leaf-wise роста деревьев для ускорения обучения.
* **XGBoost:** Использование режима DART (Dropout Multiple Additive Regression Trees) для дополнительной регуляризации ансамбля.

### 4. Временная валидация и Бизнес-метрики
* Использован **Time-based split** по колонке `PurchDate` (33% Train / 33% Validation / 33% Test) для предотвращения заглядывания в будущее (Data Leakage).
* Качество моделей измерялось и оптимизировалось по метрике **Gini Score**, что напрямую отражает способность модели ранжировать риски для бизнеса.