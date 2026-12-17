
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from scipy.optimize import curve_fit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor, GradientBoostingRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.base import clone
from sklearn.tree import plot_tree
# ==========================================
# 1. НАСТРОЙКИ ПРОЕКТА
# ==========================================

VARIANT = 20
FILE_NAME = "Lab3_Dataset.xlsx"

# Определяем путь к папке проекта
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Создаем папку для графиков
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


# Функция сохранения графиков
def save_plot(filename):
    path = os.path.join(PLOTS_DIR, filename)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    print(f"График сохранен: {path}")


# ==========================================
# 2. ЗАГРУЗКА ДАННЫХ
# ==========================================

print("=" * 50)
print("ЛАБОРАТОРНАЯ РАБОТА №3")
print("Вариант:", VARIANT)
print("=" * 50)

print("\nЗагрузка данных...")

file_path = os.path.join(BASE_DIR, FILE_NAME)

raw_data = pd.read_excel(file_path, header=None)

# Каждый вариант занимает 6 столбцов
start_col = (VARIANT - 1) * 6
end_col = start_col + 6

data = raw_data.iloc[2:, start_col:end_col].copy()
data.columns = ["a", "b", "c", "d", "e", "y"]

# Преобразование данных в числовой формат
data = data.apply(pd.to_numeric, errors="coerce")
data = data.dropna().reset_index(drop=True)

print("\nИнформация о датасете:")
data.info()

print("\nПервые 5 строк:")
print(data.head())

print("\nРазмер датасета:", data.shape)


# ==========================================
# 3. РАЗДЕЛЕНИЕ НА ВЫБОРКИ
# ==========================================

X = data[["a", "b", "c", "d", "e"]]
y = data["y"]

n = len(data)

# 70% — обучение
# 15% — валидация
# 15% — тестирование

train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_train = X.iloc[:train_end]
X_val = X.iloc[train_end:val_end]
X_test = X.iloc[val_end:]

y_train = y.iloc[:train_end]
y_val = y.iloc[train_end:val_end]
y_test = y.iloc[val_end:]

print("\nРазделение данных:")
print(f"Train:      {len(X_train)} ({len(X_train)/n*100:.1f}%)")
print(f"Validation: {len(X_val)} ({len(X_val)/n*100:.1f}%)")
print(f"Test:       {len(X_test)} ({len(X_test)/n*100:.1f}%)")


# ==========================================
# 4. МАСШТАБИРОВАНИЕ ДАННЫХ
# ==========================================

scaler_X = StandardScaler()
scaler_y = StandardScaler()

# Обучаем масштабирование только на train
X_train_scaled = scaler_X.fit_transform(X_train)

# Применяем те же параметры к val и test
X_val_scaled = scaler_X.transform(X_val)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(
    y_train.to_numpy().reshape(-1, 1)
).ravel()

y_val_scaled = scaler_y.transform(
    y_val.to_numpy().reshape(-1, 1)
).ravel()

y_test_scaled = scaler_y.transform(
    y_test.to_numpy().reshape(-1, 1)
).ravel()

print("\nМасштабирование успешно выполнено.")


# ==========================================
# 5. ГРАФИК ПРИЗНАКОВ И ЦЕЛЕВОЙ ПЕРЕМЕННОЙ
# ==========================================

# Нормализация исключительно для отображения
plot_data = (
    data - data.min()
) / (
    data.max() - data.min()
)

plt.figure(figsize=(15, 7))

for column in plot_data.columns:
    plt.plot(
        plot_data.index,
        plot_data[column],
        label=column,
        linewidth=1
    )

plt.axvline(
    train_end,
    color="black",
    linestyle="--",
    label="Train / Validation"
)

plt.axvline(
    val_end,
    color="red",
    linestyle="--",
    label="Validation / Test"
)

plt.title("Признаки и целевая переменная (вариант 20)")
plt.xlabel("Номер наблюдения")
plt.ylabel("Нормализованное значение")

plt.legend()
plt.grid()
plt.tight_layout()

save_plot("01_features.png")
plt.show()
plt.close()


# ==========================================
# 6. КОРРЕЛЯЦИОННАЯ МАТРИЦА
# ==========================================

correlation_matrix = data.corr()

print("\nКорреляционная матрица:")
print(correlation_matrix.round(4))

plt.figure(figsize=(9, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".3f",
    linewidths=0.5
)

plt.title("Матрица корреляций (вариант 20)")
plt.tight_layout()

save_plot("02_correlation.png")
plt.show()
plt.close()


# ==========================================
# 7. ОПРЕДЕЛЕНИЕ НАИБОЛЬШЕЙ КОРРЕЛЯЦИИ
# ==========================================

target_correlation = correlation_matrix["y"].drop("y")

best_feature = target_correlation.abs().idxmax()

print("\nКорреляция признаков с целевой переменной:")

for feature, value in target_correlation.items():
    print(f"{feature}: {value:.6f}")

print("\nНаиболее коррелирующий признак:", best_feature)

print(
    "Коэффициент корреляции:",
    round(target_correlation[best_feature], 6)
)

# ==========================================
# 8. ПОСТРОЕНИЕ МОДЕЛЕЙ РЕГРЕССИИ
# ==========================================

print("\n" + "=" * 50)
print("ПОСТРОЕНИЕ МОДЕЛЕЙ РЕГРЕССИИ")
print("=" * 50)

results = {}
predictions = {}


# ------------------------------------------
# 8.1. ПРОСТАЯ ЛИНЕЙНАЯ РЕГРЕССИЯ
# ------------------------------------------

print("\n1. Простая линейная регрессия")

simple_model = LinearRegression()

simple_model.fit(
    X_train[[best_feature]],
    y_train
)

simple_prediction = simple_model.predict(
    X_test[[best_feature]]
)

predictions["Простая линейная"] = simple_prediction

print("Используемый признак:", best_feature)
print("Коэффициент:", simple_model.coef_[0])
print("Свободный член:", simple_model.intercept_)


# ------------------------------------------
# 8.2. МНОЖЕСТВЕННАЯ ЛИНЕЙНАЯ РЕГРЕССИЯ
# ------------------------------------------

print("\n2. Множественная линейная регрессия")

multiple_model = LinearRegression()

multiple_model.fit(X_train, y_train)

multiple_prediction = multiple_model.predict(X_test)

predictions["Множественная линейная"] = multiple_prediction

print("Коэффициенты:", multiple_model.coef_)
print("Свободный член:", multiple_model.intercept_)


# ------------------------------------------
# 8.3. НЕЛИНЕЙНАЯ РЕГРЕССИЯ
# ------------------------------------------

print("\n3. Нелинейная регрессия")

# Модель с линейными и квадратичными членами
def nonlinear_model(X, *params):
    a, b, c, d, e = X

    return (
        params[0]
        + params[1] * a
        + params[2] * b
        + params[3] * c
        + params[4] * d
        + params[5] * e
        + params[6] * a**2
        + params[7] * b**2
        + params[8] * c**2
        + params[9] * d**2
        + params[10] * e**2
    )


# curve_fit работает с массивами всех пяти признаков
nonlinear_params, covariance = curve_fit(
    nonlinear_model,
    X_train_scaled.T,
    y_train_scaled,
    p0=np.zeros(11),
    maxfev=50000
)

# Получаем прогноз на тестовой выборке
nonlinear_prediction_scaled = nonlinear_model(
    X_test_scaled.T,
    *nonlinear_params
)

# Возвращаем прогноз к исходному масштабу
nonlinear_prediction = scaler_y.inverse_transform(
    nonlinear_prediction_scaled.reshape(-1, 1)
).ravel()

predictions["Нелинейная"] = nonlinear_prediction

print("Параметры нелинейной модели:")
print(nonlinear_params)


# ------------------------------------------
# 8.4. ОЦЕНКА КАЧЕСТВА МОДЕЛЕЙ
# ------------------------------------------

print("\n" + "=" * 50)
print("СРАВНЕНИЕ МОДЕЛЕЙ")
print("=" * 50)

for name, prediction in predictions.items():

    mae = mean_absolute_error(y_test, prediction)
    mse = mean_squared_error(y_test, prediction)
    correlation = np.corrcoef(y_test, prediction)[0, 1]

    results[name] = {
        "MAE": mae,
        "MSE": mse,
        "Correlation": correlation
    }

    print(f"\n{name}:")
    print(f"MAE: {mae:.6f}")
    print(f"MSE: {mse:.6f}")
    print(f"Корреляция: {correlation:.6f}")


# ------------------------------------------
# 8.5. ГРАФИКИ ФАКТИЧЕСКИХ И ПРОГНОЗНЫХ ЗНАЧЕНИЙ
# ------------------------------------------

for name, prediction in predictions.items():

    plt.figure(figsize=(12, 5))

    plt.plot(
        np.array(y_test),
        label="Фактические значения"
    )

    plt.plot(
        prediction,
        label="Прогноз"
    )

    plt.title(f"Сравнение фактических и прогнозных значений: {name}")
    plt.xlabel("Номер наблюдения")
    plt.ylabel("Значение y")
    plt.legend()
    plt.grid()
    plt.tight_layout()

    filename = name.replace(" ", "_").lower()
    save_plot(f"regression_{filename}.png")

    plt.show()
    plt.close()


print("\nМодели регрессии построены.")
# ==========================================
# 9. МОДЕЛИ МАШИННОГО ОБУЧЕНИЯ
# ==========================================

print("\n" + "=" * 50)
print("МОДЕЛИ МАШИННОГО ОБУЧЕНИЯ")
print("=" * 50)

# Используем масштабированные данные
X_train_ml = X_train_scaled
X_test_ml = X_test_scaled

# Раздел для хранения лучших моделей
best_models = {}


# ------------------------------------------
# 9.1. KNN — МЕТОД БЛИЖАЙШИХ СОСЕДЕЙ
# ------------------------------------------

print("\n1. KNN — поиск лучших параметров")

knn_params = {
    "n_neighbors": [3, 5, 7, 9, 11, 15],
    "weights": ["uniform", "distance"],
    "p": [1, 2]
}

knn_search = GridSearchCV(
    KNeighborsRegressor(),
    knn_params,
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

knn_search.fit(X_train_ml, y_train_scaled)

knn_best = knn_search.best_estimator_

knn_prediction_scaled = knn_best.predict(X_test_ml)

knn_prediction = scaler_y.inverse_transform(
    knn_prediction_scaled.reshape(-1, 1)
).ravel()

best_models["KNN"] = knn_best
predictions["KNN"] = knn_prediction

print("Лучшие параметры:", knn_search.best_params_)


# ------------------------------------------
# 9.2. SVM — МЕТОД ОПОРНЫХ ВЕКТОРОВ
# ------------------------------------------

print("\n2. SVM — поиск лучших параметров")

svm_params = {
    "kernel": ["linear", "rbf"],
    "C": [0.1, 1, 10, 100],
    "epsilon": [0.01, 0.1, 0.2]
}

svm_search = GridSearchCV(
    SVR(),
    svm_params,
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

svm_search.fit(X_train_ml, y_train_scaled)

svm_best = svm_search.best_estimator_

svm_prediction_scaled = svm_best.predict(X_test_ml)

svm_prediction = scaler_y.inverse_transform(
    svm_prediction_scaled.reshape(-1, 1)
).ravel()

best_models["SVM"] = svm_best
predictions["SVM"] = svm_prediction

print("Лучшие параметры:", svm_search.best_params_)


# ------------------------------------------
# 9.3. DECISION TREE — ДЕРЕВО РЕШЕНИЙ
# ------------------------------------------

print("\n3. Decision Tree — поиск лучших параметров")

tree_params = {
    "max_depth": [None, 3, 5, 10, 15],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

tree_search = GridSearchCV(
    DecisionTreeRegressor(random_state=42),
    tree_params,
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

tree_search.fit(X_train_ml, y_train_scaled)

tree_best = tree_search.best_estimator_

tree_prediction_scaled = tree_best.predict(X_test_ml)

tree_prediction = scaler_y.inverse_transform(
    tree_prediction_scaled.reshape(-1, 1)
).ravel()

best_models["Decision Tree"] = tree_best
predictions["Decision Tree"] = tree_prediction

print("Лучшие параметры:", tree_search.best_params_)


# ------------------------------------------
# 9.4. ОЦЕНКА КАЧЕСТВА МОДЕЛЕЙ
# ------------------------------------------

print("\n" + "=" * 50)
print("РЕЗУЛЬТАТЫ МАШИННОГО ОБУЧЕНИЯ")
print("=" * 50)

for name in best_models:

    prediction = predictions[name]

    mae = mean_absolute_error(y_test, prediction)
    mse = mean_squared_error(y_test, prediction)
    correlation = np.corrcoef(y_test, prediction)[0, 1]

    results[name] = {
        "MAE": mae,
        "MSE": mse,
        "Correlation": correlation
    }

    print(f"\n{name}:")
    print(f"MAE: {mae:.6f}")
    print(f"MSE: {mse:.6f}")
    print(f"Корреляция: {correlation:.6f}")


# ------------------------------------------
# 9.5. ГРАФИКИ ПРОГНОЗОВ
# ------------------------------------------

for name in best_models:

    prediction = predictions[name]

    plt.figure(figsize=(12, 5))

    plt.plot(
        np.array(y_test),
        label="Фактические значения"
    )

    plt.plot(
        prediction,
        label="Прогноз"
    )

    plt.title(f"Фактические и прогнозные значения: {name}")
    plt.xlabel("Номер наблюдения")
    plt.ylabel("Значение y")
    plt.legend()
    plt.grid()
    plt.tight_layout()

    filename = name.replace(" ", "_").lower()
    save_plot(f"ml_{filename}.png")

    plt.show()
    plt.close()

# ==========================================
# 10. АНСАМБЛЕВЫЕ МЕТОДЫ РЕГРЕССИИ
# ==========================================

print("\n" + "=" * 50)
print("АНСАМБЛЕВЫЕ МЕТОДЫ РЕГРЕССИИ")
print("=" * 50)

ensemble_models = {}


# ------------------------------------------
# 10.1. RANDOM FOREST
# ------------------------------------------

print("\n1. Random Forest — поиск параметров")

rf_params = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 5, 10, 15],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

rf_search = GridSearchCV(
    RandomForestRegressor(random_state=42),
    rf_params,
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

rf_search.fit(X_train_ml, y_train_scaled)

rf_best = rf_search.best_estimator_

rf_prediction_scaled = rf_best.predict(X_test_ml)

rf_prediction = scaler_y.inverse_transform(
    rf_prediction_scaled.reshape(-1, 1)
).ravel()

ensemble_models["Random Forest"] = rf_best
predictions["Random Forest"] = rf_prediction

print("Лучшие параметры:", rf_search.best_params_)


# ------------------------------------------
# 10.2. BAGGING
# ------------------------------------------

print("\n2. Bagging — поиск параметров")

bagging_params = {
    "n_estimators": [10, 30, 50],
    "max_samples": [0.5, 0.8, 1.0],
    "max_features": [0.5, 0.8, 1.0]
}

bagging_search = GridSearchCV(
    BaggingRegressor(random_state=42),
    bagging_params,
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

bagging_search.fit(X_train_ml, y_train_scaled)

bagging_best = bagging_search.best_estimator_

bagging_prediction_scaled = bagging_best.predict(X_test_ml)

bagging_prediction = scaler_y.inverse_transform(
    bagging_prediction_scaled.reshape(-1, 1)
).ravel()

ensemble_models["Bagging"] = bagging_best
predictions["Bagging"] = bagging_prediction

print("Лучшие параметры:", bagging_search.best_params_)


# ------------------------------------------
# 10.3. GRADIENT BOOSTING
# ------------------------------------------

print("\n3. Gradient Boosting — поиск параметров")

gb_params = {
    "n_estimators": [50, 100, 200],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [2, 3, 5],
    "subsample": [0.8, 1.0]
}

gb_search = GridSearchCV(
    GradientBoostingRegressor(random_state=42),
    gb_params,
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

gb_search.fit(X_train_ml, y_train_scaled)

gb_best = gb_search.best_estimator_

gb_prediction_scaled = gb_best.predict(X_test_ml)

gb_prediction = scaler_y.inverse_transform(
    gb_prediction_scaled.reshape(-1, 1)
).ravel()

ensemble_models["Gradient Boosting"] = gb_best
predictions["Gradient Boosting"] = gb_prediction

print("Лучшие параметры:", gb_search.best_params_)


# ------------------------------------------
# 10.4. ОЦЕНКА КАЧЕСТВА
# ------------------------------------------

print("\n" + "=" * 50)
print("РЕЗУЛЬТАТЫ АНСАМБЛЕВЫХ МОДЕЛЕЙ")
print("=" * 50)

for name in ensemble_models:

    prediction = predictions[name]

    mae = mean_absolute_error(y_test, prediction)
    mse = mean_squared_error(y_test, prediction)
    correlation = np.corrcoef(y_test, prediction)[0, 1]

    results[name] = {
        "MAE": mae,
        "MSE": mse,
        "Correlation": correlation
    }

    print(f"\n{name}:")
    print(f"MAE: {mae:.6f}")
    print(f"MSE: {mse:.6f}")
    print(f"Корреляция: {correlation:.6f}")


# ------------------------------------------
# 10.5. ГРАФИКИ ПРОГНОЗОВ
# ------------------------------------------

for name in ensemble_models:

    prediction = predictions[name]

    plt.figure(figsize=(12, 5))

    plt.plot(
        np.array(y_test),
        label="Фактические значения"
    )

    plt.plot(
        prediction,
        label="Прогноз"
    )

    plt.title(f"Фактические и прогнозные значения: {name}")
    plt.xlabel("Номер наблюдения")
    plt.ylabel("Значение y")
    plt.legend()
    plt.grid()
    plt.tight_layout()

    filename = name.replace(" ", "_").lower()
    save_plot(f"ensemble_{filename}.png")

    plt.show()
    plt.close()


print("\nАнсамблевые модели успешно обучены.")
print("\nТри модели машинного обучения успешно обучены.")
# ==========================================
# 11. НЕЙРОННЫЕ СЕТИ
# ==========================================

print("\n" + "=" * 50)
print("НЕЙРОННЫЕ СЕТИ")
print("=" * 50)

nn_results = {}


# ------------------------------------------
# ФУНКЦИЯ ОБУЧЕНИЯ НЕЙРОННОЙ СЕТИ
# ------------------------------------------

def train_neural_network(horizon, architecture_name):

    print(f"\nГоризонт прогнозирования: {horizon} шаг(ов)")
    print(f"Архитектура: {architecture_name}")

    # Формируем целевую переменную на будущее
    X_nn = data[["a", "b", "c", "d", "e"]].iloc[:-horizon].copy()
    y_nn = data["y"].shift(-horizon).iloc[:-horizon].copy()

    X_nn = X_nn.reset_index(drop=True)
    y_nn = y_nn.reset_index(drop=True)

    # Хронологическое разделение
    n_nn = len(X_nn)

    train_end_nn = int(n_nn * 0.70)
    val_end_nn = int(n_nn * 0.85)

    X_train_nn = X_nn.iloc[:train_end_nn]
    X_val_nn = X_nn.iloc[train_end_nn:val_end_nn]
    X_test_nn = X_nn.iloc[val_end_nn:]

    y_train_nn = y_nn.iloc[:train_end_nn]
    y_val_nn = y_nn.iloc[train_end_nn:val_end_nn]
    y_test_nn = y_nn.iloc[val_end_nn:]

    # Масштабирование только по обучающей выборке
    scaler_x_nn = StandardScaler()
    scaler_y_nn = StandardScaler()

    X_train_nn_scaled = scaler_x_nn.fit_transform(X_train_nn)
    X_val_nn_scaled = scaler_x_nn.transform(X_val_nn)
    X_test_nn_scaled = scaler_x_nn.transform(X_test_nn)

    y_train_nn_scaled = scaler_y_nn.fit_transform(
        y_train_nn.to_numpy().reshape(-1, 1)
    )

    y_val_nn_scaled = scaler_y_nn.transform(
        y_val_nn.to_numpy().reshape(-1, 1)
    )

    # Создание архитектуры
    model = Sequential()
    model.add(Input(shape=(5,)))

    if architecture_name == "Перцептрон":
        model.add(Dense(1, activation="linear"))

    elif architecture_name == "MLP":
        model.add(Dense(32, activation="relu"))
        model.add(Dense(1, activation="linear"))

    elif architecture_name == "Глубокая сеть":
        model.add(Dense(128, activation="relu"))
        model.add(Dense(64, activation="relu"))
        model.add(Dense(32, activation="relu"))
        model.add(Dense(1, activation="linear"))

    # Компиляция модели
    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )

    # Остановка при отсутствии улучшения
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=12,
        restore_best_weights=True
    )

    # Обучение
    history = model.fit(
        X_train_nn_scaled,
        y_train_nn_scaled,
        validation_data=(
            X_val_nn_scaled,
            y_val_nn_scaled
        ),
        epochs=100,
        batch_size=32,
        callbacks=[early_stopping],
        verbose=0
    )

    # Количество параметров
    parameters = model.count_params()

    # Прогноз
    prediction_scaled = model.predict(
        X_test_nn_scaled,
        verbose=0
    )

    prediction = scaler_y_nn.inverse_transform(
        prediction_scaled
    ).ravel()

    # Оценка качества
    mae = mean_absolute_error(y_test_nn, prediction)
    mse = mean_squared_error(y_test_nn, prediction)

    correlation = np.corrcoef(
        y_test_nn,
        prediction
    )[0, 1]

    key = f"{architecture_name}, горизонт {horizon}"

    nn_results[key] = {
        "Parameters": parameters,
        "MAE": mae,
        "MSE": mse,
        "Correlation": correlation
    }

    print("Количество параметров:", parameters)
    print(f"MAE: {mae:.6f}")
    print(f"MSE: {mse:.6f}")
    print(f"Корреляция: {correlation:.6f}")

    # --------------------------------------
    # ГРАФИК ФАКТИЧЕСКИХ И ПРОГНОЗНЫХ ЗНАЧЕНИЙ
    # --------------------------------------

    plt.figure(figsize=(12, 5))

    plt.plot(
        np.array(y_test_nn),
        label="Фактические значения"
    )

    plt.plot(
        prediction,
        label="Прогноз"
    )

    plt.title(f"{architecture_name}, прогноз на {horizon} шаг(ов)")
    plt.xlabel("Номер наблюдения")
    plt.ylabel("Значение y")
    plt.legend()
    plt.grid()
    plt.tight_layout()

    save_plot(f"nn_{architecture_name}_{horizon}_forecast.png")

    plt.show()
    plt.close()

    # --------------------------------------
    # ГРАФИКИ ОБУЧЕНИЯ: LOSS И MAE
    # --------------------------------------

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    plt.plot(history.history["loss"], label="Обучение")
    plt.plot(history.history["val_loss"], label="Валидация")

    plt.title("Функция потерь MSE")
    plt.xlabel("Эпоха")
    plt.ylabel("MSE")
    plt.legend()
    plt.grid()

    plt.subplot(1, 2, 2)

    plt.plot(history.history["mae"], label="Обучение")
    plt.plot(history.history["val_mae"], label="Валидация")

    plt.title("Средняя абсолютная ошибка MAE")
    plt.xlabel("Эпоха")
    plt.ylabel("MAE")
    plt.legend()
    plt.grid()

    plt.suptitle(f"{architecture_name}, горизонт {horizon}")
    plt.tight_layout()

    save_plot(f"nn_{architecture_name}_{horizon}_learning.png")

    plt.show()
    plt.close()


# ------------------------------------------
# ОБУЧЕНИЕ ВСЕХ АРХИТЕКТУР
# ------------------------------------------

architectures = [
    "Перцептрон",
    "MLP",
    "Глубокая сеть"
]

horizons = [1, 7]

for horizon in horizons:
    for architecture in architectures:
        train_neural_network(horizon, architecture)


# ------------------------------------------
# ИТОГОВОЕ СРАВНЕНИЕ НЕЙРОННЫХ СЕТЕЙ
# ------------------------------------------

print("\n" + "=" * 50)
print("СРАВНЕНИЕ НЕЙРОННЫХ СЕТЕЙ")
print("=" * 50)

nn_comparison = pd.DataFrame.from_dict(
    nn_results,
    orient="index"
)

print(nn_comparison.round(6))
# ==========================================
# 12. ИТОГОВОЕ СРАВНЕНИЕ МОДЕЛЕЙ
# ==========================================

print("\n" + "=" * 50)
print("ИТОГОВОЕ СРАВНЕНИЕ ВСЕХ МОДЕЛЕЙ")
print("=" * 50)


# ------------------------------------------
# 12.1. ОБЩАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ
# ------------------------------------------

comparison_df = pd.DataFrame.from_dict(
    results,
    orient="index"
)

comparison_df = comparison_df.sort_values("MAE")

print("\nРезультаты всех моделей:")
print(comparison_df.round(6))

print("\nЛучшая модель по MAE:")
print(comparison_df["MAE"].idxmin())

print("\nЛучшая модель по MSE:")
print(comparison_df["MSE"].idxmin())

print("\nЛучшая модель по корреляции:")
print(comparison_df["Correlation"].idxmax())


# ------------------------------------------
# 12.2. ГРАФИК СРАВНЕНИЯ MAE И MSE
# ------------------------------------------

plt.figure(figsize=(14, 7))

comparison_df[["MAE", "MSE"]].plot(
    kind="bar",
    figsize=(14, 7)
)

plt.title("Сравнение ошибок моделей")
plt.xlabel("Модель")
plt.ylabel("Значение ошибки")
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y")
plt.tight_layout()

save_plot("comparison_errors.png")
plt.show()
plt.close()


# ------------------------------------------
# 12.3. СРАВНЕНИЕ КОРРЕЛЯЦИИ
# ------------------------------------------

plt.figure(figsize=(12, 6))

comparison_df["Correlation"].plot(kind="bar")

plt.title("Корреляция прогнозов с фактическими значениями")
plt.xlabel("Модель")
plt.ylabel("Коэффициент корреляции")
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y")
plt.tight_layout()

save_plot("comparison_correlation.png")
plt.show()
plt.close()


# ------------------------------------------
# 12.4. ГРАФИКИ ОСТАТКОВ
# ------------------------------------------

for name, prediction in predictions.items():

    residuals = np.array(y_test) - prediction

    plt.figure(figsize=(10, 5))

    plt.scatter(
        prediction,
        residuals,
        alpha=0.6
    )

    plt.axhline(
        0,
        color="red",
        linestyle="--"
    )

    plt.title(f"График остатков: {name}")
    plt.xlabel("Прогнозные значения")
    plt.ylabel("Остатки")
    plt.grid()
    plt.tight_layout()

    filename = name.replace(" ", "_").lower()

    save_plot(f"residuals_{filename}.png")

    plt.show()
    plt.close()


# ------------------------------------------
# 12.5. ГРАФИКИ АППРОКСИМАЦИИ
# ------------------------------------------

# Простая линейная регрессия
plt.figure(figsize=(9, 6))

feature_values = X_test[best_feature].to_numpy()

order = np.argsort(feature_values)

plt.scatter(
    feature_values,
    y_test,
    label="Фактические значения"
)

plt.plot(
    feature_values[order],
    simple_prediction[order],
    color="red",
    label="Линейная модель"
)

plt.title("Аппроксимация простой линейной регрессией")
plt.xlabel(best_feature)
plt.ylabel("y")
plt.legend()
plt.grid()
plt.tight_layout()

save_plot("approximation_simple.png")
plt.show()
plt.close()


# Множественная линейная регрессия
plt.figure(figsize=(9, 6))

plt.scatter(
    y_test,
    multiple_prediction,
    alpha=0.7
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--",
    label="Идеальный прогноз"
)

plt.title("Аппроксимация множественной регрессией")
plt.xlabel("Фактические значения")
plt.ylabel("Прогнозные значения")
plt.legend()
plt.grid()
plt.tight_layout()

save_plot("approximation_multiple.png")
plt.show()
plt.close()


# Нелинейная регрессия
plt.figure(figsize=(9, 6))

plt.scatter(
    y_test,
    predictions["Нелинейная"],
    alpha=0.7
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--",
    label="Идеальный прогноз"
)

plt.title("Аппроксимация нелинейной регрессией")
plt.xlabel("Фактические значения")
plt.ylabel("Прогнозные значения")
plt.legend()
plt.grid()
plt.tight_layout()

save_plot("approximation_nonlinear.png")
plt.show()
plt.close()


# ------------------------------------------
# 12.6. ДЕРЕВО РЕШЕНИЙ
# ------------------------------------------

plt.figure(figsize=(20, 10))

plot_tree(
    best_models["Decision Tree"],
    feature_names=["a", "b", "c", "d", "e"],
    filled=True,
    rounded=True,
    max_depth=3
)

plt.title("Структура дерева решений")
plt.tight_layout()

save_plot("decision_tree_structure.png")
plt.show()
plt.close()


# ------------------------------------------
# 12.7. ВАЖНОСТЬ ПРИЗНАКОВ
# ------------------------------------------

tree_models = {
    "Decision Tree": best_models["Decision Tree"],
    "Random Forest": ensemble_models["Random Forest"],
    "Gradient Boosting": ensemble_models["Gradient Boosting"]
}

feature_importances = {}

for name, model in tree_models.items():

    importance = model.feature_importances_

    feature_importances[name] = importance

    plt.figure(figsize=(8, 5))

    plt.bar(
        ["a", "b", "c", "d", "e"],
        importance
    )

    plt.title(f"Важность признаков: {name}")
    plt.xlabel("Признак")
    plt.ylabel("Важность")
    plt.grid(axis="y")
    plt.tight_layout()

    filename = name.replace(" ", "_").lower()

    save_plot(f"importance_{filename}.png")

    plt.show()
    plt.close()


# ------------------------------------------
# 12.8. ДЕНДРОГРАММА ДЕРЕВЬЕВ
# ------------------------------------------

from scipy.cluster.hierarchy import linkage, dendrogram

plt.figure(figsize=(10, 6))

importance_matrix = np.array(
    list(feature_importances.values())
)

linkage_matrix = linkage(
    importance_matrix,
    method="ward"
)

dendrogram(
    linkage_matrix,
    labels=list(feature_importances.keys())
)

plt.title("Дендрограмма сходства моделей по важности признаков")
plt.xlabel("Модель")
plt.ylabel("Расстояние")
plt.tight_layout()

save_plot("tree_models_dendrogram.png")
plt.show()
plt.close()


# ------------------------------------------
# 12.9. СРАВНЕНИЕ С МАСШТАБИРОВАНИЕМ
# ------------------------------------------

print("\nСравнение моделей с масштабированием и без него")

scaling_models = {
    "Linear Regression": LinearRegression(),
    "KNN": best_models["KNN"],
    "SVM": best_models["SVM"],
    "Decision Tree": best_models["Decision Tree"],
    "Random Forest": ensemble_models["Random Forest"],
    "Bagging": ensemble_models["Bagging"],
    "Gradient Boosting": ensemble_models["Gradient Boosting"]
}

scaling_results = []

for name, model_template in scaling_models.items():

    # Без масштабирования
    model_raw = clone(model_template)

    model_raw.fit(X_train, y_train)

    prediction_raw = model_raw.predict(X_test)

    # С масштабированием признаков
    model_scaled = clone(model_template)

    model_scaled.fit(X_train_scaled, y_train)

    prediction_scaled = model_scaled.predict(X_test_scaled)

    scaling_results.append({
        "Model": name,
        "Scaling": "Без масштабирования",
        "MAE": mean_absolute_error(y_test, prediction_raw),
        "MSE": mean_squared_error(y_test, prediction_raw),
        "Correlation": np.corrcoef(y_test, prediction_raw)[0, 1]
    })

    scaling_results.append({
        "Model": name,
        "Scaling": "С масштабированием",
        "MAE": mean_absolute_error(y_test, prediction_scaled),
        "MSE": mean_squared_error(y_test, prediction_scaled),
        "Correlation": np.corrcoef(y_test, prediction_scaled)[0, 1]
    })

scaling_df = pd.DataFrame(scaling_results)

print("\nРезультаты сравнения масштабирования:")
print(scaling_df.round(6).to_string(index=False))


# ------------------------------------------
# 12.10. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ В EXCEL
# ------------------------------------------

excel_path = os.path.join(
    BASE_DIR,
    "results_Comparison.xlsx"
)

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:

    comparison_df.to_excel(
        writer,
        sheet_name="All Models"
    )

    nn_comparison.to_excel(
        writer,
        sheet_name="Neural Networks"
    )

    scaling_df.to_excel(
        writer,
        sheet_name="Scaling Comparison",
        index=False
    )

    pd.DataFrame(
        feature_importances,
        index=["a", "b", "c", "d", "e"]
    ).to_excel(
        writer,
        sheet_name="Feature Importance"
    )

print("\nExcel-файл успешно сохранён:")
print(excel_path)


# ------------------------------------------
# 12.11. ЗАВЕРШЕНИЕ ЛАБОРАТОРНОЙ
# ------------------------------------------

print("\n" + "=" * 50)
print("ЛАБОРАТОРНАЯ РАБОТА №3 ЗАВЕРШЕНА")
print("=" * 50)

print("\nЛучшая модель по MAE:", comparison_df["MAE"].idxmin())
print("Лучшая модель по MSE:", comparison_df["MSE"].idxmin())
print(
    "Лучшая модель по корреляции:",
    comparison_df["Correlation"].idxmax()
)

print("\nВсе графики находятся в папке:", PLOTS_DIR)
print("Итоговая таблица:", excel_path)
# ==========================================
# 9. ЗАВЕРШЕНИЕ ПЕРВОГО ЭТАПА
# ==========================================

print("\n" + "=" * 50)
print("ПЕРВЫЙ ЭТАП ЛАБОРАТОРНОЙ РАБОТЫ ЗАВЕРШЕН")
print("=" * 50)

print("\nВсе графики сохранены в папке:")
print(PLOTS_DIR)

print("\nСозданные файлы:")
print("01_features.png")
print("02_correlation.png")
