# Neural Networks & Backpropagation From Scratch 

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![NumPy](https://img.shields.io/badge/Math-NumPy-013243.svg?logo=numpy)
![PyTorch](https://img.shields.io/badge/DL-PyTorch%20%7C%20TensorFlow-EE4C2C.svg?logo=pytorch)
![Deep Learning](https://img.shields.io/badge/DL-From_Scratch-success.svg)

## О проекте (About the Project)
Построить нейросеть с помощью PyTorch или TensorFlow — задача нескольких строк кода. Но чтобы по-настоящему понимать, как обучаются глубокие нейронные сети, необходимо заглянуть под капот. 

В этом репозитории **с нуля (на чистом Python и NumPy) реализован полносвязный многослойный перцептрон (MLP)**. Проект включает в себя математический вывод и программирование прямого прохода (forward pass), алгоритма обратного распространения ошибки (backpropagation) через матричное дифференцирование, а также кастомных оптимизаторов и функций активации.

Для оценки качества и сравнения, написанная с нуля нейросеть тестируется на реальной бизнес-задаче (Kaggle: "Don’t Get Kicked") параллельно с индустриальными фреймворками.

---

## Технологический стек
* **Math & Core:** `numpy`, матричное дифференцирование (Matrix Calculus).
* **Deep Learning Frameworks:** `PyTorch` / `TensorFlow` (для бенчмаркинга), `scikit-learn` (`MLPClassifier`).
* **Data Processing:** `pandas`, `scikit-learn` (LabelEncoder, OHE).

---

## Ключевые этапы и достижения (Key Highlights)

### 1. Multi-Layer Perceptron (MLP) "Under the Hood"
Вместо использования готовых `nn.Linear` и `loss.backward()`, архитектура сети написана полностью вручную:
* **Forward Pass:** Векторизованные матричные умножения для прямого распространения сигнала (с поддержкой батчей / batching).
* **Backpropagation:** Математически вычислены и реализованы градиенты функции потерь (Binary Cross Entropy / Log Loss) по весам $\mathbf{W}$ и смещениям $\mathbf{b}$ с использованием цепного правила (Chain Rule).
* **Training Loop:** Написан кастомный цикл обучения (эпохи, батчи, расчет метрик на валидации).

### 2. Кастомные функции активации (Activation Functions)
Реализованы функции активации и их производные (для бэкпропагации):
* **Sigmoid**
* **ReLU**
* **Cosine** (в качестве эксперимента для оценки влияния немонотонных функций на сходимость).

### 3. Оптимизаторы: SGD и Adam с нуля (Optimizers)
* **SGD (Stochastic Gradient Descent):** Базовый алгоритм обновления весов.
* **Adam (Adaptive Moment Estimation):** Реализован продвинутый алгоритм с экспоненциальным сглаживанием градиентов (Momentum) и адаптивным шагом (RMSProp), что радикально ускорило сходимость нейросети.

### 4. Бенчмаркинг с SOTA-фреймворками (Evaluation)
* Обучение проводилось с использованием **Time-based split** для контроля Data Leakage.
* Качество самописной нейросети (по метрике **Gini Score**) сопоставлено с результатами `sklearn.neural_network.MLPClassifier` и аналогичной архитектуры, собранной на базе **PyTorch / TensorFlow**. Разница в метриках минимальна, что подтверждает математическую корректность кастомной реализации.