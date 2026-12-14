"""Комплекс лабораторных работ по математическому моделированию.

Приложение содержит девять вкладок. Математические расчёты вынесены
в самостоятельные функции и классы, графический интерфейс отвечает
только за ввод данных, запуск расчётов и отображение результатов.

Зависимости: Python 3.10+, matplotlib.
"""

from __future__ import annotations

import math
from pathlib import Path
import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox, ttk
from typing import Callable, Iterable, Sequence

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ============================================================================
# МАТЕМАТИЧЕСКОЕ ЯДРО
# ============================================================================


@dataclass
class SampleSummary:
    values: list[float]
    count: int
    mean: float
    variance: float
    std: float


@dataclass
class GroupedSample:
    edges: list[float]
    counts: list[int]
    relative: list[float]
    cumulative: list[float]
    width: float


@dataclass
class RegressionFit:
    original_x: list[list[float]]
    fit_x: list[list[float]]
    y: list[float]
    predicted: list[float]
    coefficients: list[float]
    residual_sum: float
    transformed: str | None = None


class InputDataError(ValueError):
    """Ошибка входных данных, которую можно показать пользователю."""


def parse_numbers(raw: str, minimum: int = 1) -> list[float]:
    """Преобразует строку с числами в список вещественных значений."""
    tokens = raw.replace(",", " ").replace(";", " ").split()
    if len(tokens) < minimum:
        raise InputDataError(f"Необходимо ввести не менее {minimum} значений.")
    try:
        values = [float(token) for token in tokens]
    except ValueError as exc:
        raise InputDataError("В данных обнаружено значение, не являющееся числом.") from exc
    if not all(math.isfinite(value) for value in values):
        raise InputDataError("Все значения выборки должны быть конечными числами.")
    return values


def describe_sample(values: Sequence[float]) -> SampleSummary:
    """Вычисляет среднее, несмещённую дисперсию и выборочное СКО."""
    data = [float(value) for value in values]
    size = len(data)
    if size < 2:
        raise InputDataError("Для расчёта дисперсии необходимо минимум два наблюдения.")

    # На защите могу объяснить так: сначала нахожу среднее арифметическое,
    # затем сумму квадратов отклонений. Деление на n-1 даёт несмещённую оценку дисперсии.
    average = sum(data) / size
    sum_squares = sum((value - average) ** 2 for value in data)
    variance = sum_squares / (size - 1)
    deviation = math.sqrt(max(variance, 0.0))
    return SampleSummary(data, size, average, variance, deviation)


def make_grouped_sample(values: Sequence[float]) -> GroupedSample:
    """Строит интервальный ряд по формуле Стерджесса.

    Ширина интервала: h = R / (1 + 3.22 ln(n)). Последний интервал
    при необходимости делается короче, чтобы его правая граница совпала
    с максимальным наблюдением.
    """
    data = list(values)
    size = len(data)
    if size < 2:
        raise InputDataError("Для построения интервального ряда нужно минимум два числа.")

    low, high = min(data), max(data)
    span = high - low

    # При нулевом размахе все наблюдения помещаются в один искусственный интервал.
    if math.isclose(span, 0.0, abs_tol=1e-14):
        half_width = 0.5 if low == 0 else max(abs(low) * 0.05, 0.5)
        edges = [low - half_width, high + half_width]
        width = edges[1] - edges[0]
    else:
        # Здесь использую формулу Стерджесса для ширины интервала: h = R / (1 + 3.22·ln(n)).
        # Смысл разбиения — сгруппировать наблюдения, чтобы построить интервальный ряд.
        width = span / (1.0 + 3.22 * math.log(size))
        interval_count = max(1, math.ceil(span / width))
        edges = [low + i * width for i in range(interval_count)]
        edges.append(high)
        # Исключаем возможный микроскопический последний интервал из-за округления.
        cleaned = [edges[0]]
        for edge in edges[1:]:
            if edge - cleaned[-1] > 1e-12:
                cleaned.append(edge)
        if cleaned[-1] < high:
            cleaned.append(high)
        edges = cleaned

    counts = [0] * (len(edges) - 1)
    for value in data:
        # Полуоткрытые интервалы, кроме последнего, который включает правую границу.
        placed = False
        for index in range(len(counts)):
            left, right = edges[index], edges[index + 1]
            belongs = left <= value < right
            if index == len(counts) - 1:
                belongs = left <= value <= right
            if belongs:
                counts[index] += 1
                placed = True
                break
        if not placed:
            # Защита от погрешности округления правой границы.
            counts[-1] += 1

    relative = [count / size for count in counts]
    cumulative: list[float] = []
    running = 0.0
    for frequency in relative:
        running += frequency
        cumulative.append(running)

    return GroupedSample(edges, counts, relative, cumulative, width)


def skewness_and_excess(summary: SampleSummary) -> tuple[float, float]:
    """Коэффициент асимметрии и эксцесс по формулам лабораторной работы."""
    if summary.std == 0:
        raise InputDataError("При нулевом СКО коэффициенты A и E не определены.")
    mean, deviation, size = summary.mean, summary.std, summary.count
    third = sum((x - mean) ** 3 for x in summary.values)
    fourth = sum((x - mean) ** 4 for x in summary.values)
    # A показывает направление и величину асимметрии; E характеризует островершинность.
    # Для нормального закона теоретические значения обоих показателей равны нулю.
    asymmetry = third / ((size - 1) * deviation**3)
    excess = fourth / ((size - 1) * deviation**4) - 3.0
    return asymmetry, excess


def laplace_from_zero(z: float) -> float:
    """Табличная функция Лапласа: интеграл стандартной плотности от 0 до z."""
    return 0.5 * math.erf(z / math.sqrt(2.0))


def normal_cdf(z: float) -> float:
    """Функция распределения стандартной нормальной величины."""
    # Использую erf, чтобы получить стандартную нормальную функцию распределения Φ(z)
    # без отдельной таблицы значений функции Лапласа.
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def interval_probabilities(
    grouped: GroupedSample,
    summary: SampleSummary,
    include_tails: bool = False,
) -> list[float]:
    """Рассчитывает нормальные вероятности для интервалов.

    По умолчанию используются конечные интервалы из ЛР1. При include_tails=True
    первая категория охватывает (-∞, edge[1]), а последняя — [edge[-2], +∞),
    поэтому вероятности суммируются в единицу. Второй режим полезен для проверки
    критерия Пирсона, когда все категории должны покрывать числовую ось.
    """
    if summary.std <= 0:
        raise InputDataError("Нельзя рассчитать нормальные вероятности при нулевом СКО.")

    edges = grouped.edges
    total_intervals = len(edges) - 1
    result: list[float] = []

    for index in range(total_intervals):
        if include_tails and index == 0:
            probability = normal_cdf((edges[1] - summary.mean) / summary.std)
        elif include_tails and index == total_intervals - 1:
            probability = 1.0 - normal_cdf((edges[-2] - summary.mean) / summary.std)
        else:
            z_left = (edges[index] - summary.mean) / summary.std
            z_right = (edges[index + 1] - summary.mean) / summary.std
            probability = normal_cdf(z_right) - normal_cdf(z_left)
        result.append(max(0.0, probability))

    return result


def pearson_statistic(observed: Sequence[int], probabilities: Sequence[float]) -> tuple[float, list[float], list[float]]:
    """Возвращает χ², ожидаемые частоты и слагаемые статистики."""
    if len(observed) != len(probabilities):
        raise InputDataError("Количество наблюдаемых частот не совпадает с количеством вероятностей.")
    count = sum(observed)
    expected = [count * probability for probability in probabilities]
    contributions: list[float] = []
    # В критерии Пирсона сравниваю наблюдаемую частоту с ожидаемой n·Pᵢ
    # и суммирую квадраты разностей, делённые на ожидаемые частоты.
    for real, theoretical in zip(observed, expected):
        if theoretical <= 0:
            if real > 0:
                raise InputDataError("Для одного из интервалов ожидаемая частота равна нулю.")
            contributions.append(0.0)
        else:
            contributions.append((real - theoretical) ** 2 / theoretical)
    return sum(contributions), expected, contributions


# ---- Численное вычисление критических значений χ² и F ----------------------
# Оно заменяет громоздкие таблицы фиксированного размера и работает для
# степеней свободы, выходящих за пределы приведённой в исходном файле таблицы.


def _regularized_gamma_p(a: float, x: float) -> float:
    """Регуляризованная неполная гамма P(a, x), алгоритм серии/цепной дроби."""
    if a <= 0 or x < 0:
        raise ValueError("Для неполной гамма-функции нужны a > 0 и x >= 0.")
    if x == 0:
        return 0.0

    eps = 1e-14
    tiny = 1e-300
    log_factor = -x + a * math.log(x) - math.lgamma(a)

    if x < a + 1.0:
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(10000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * eps:
                break
        return min(1.0, max(0.0, total * math.exp(log_factor)))

    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / max(abs(b), tiny)
    if b < 0:
        d = -d
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    q = math.exp(log_factor) * h
    return min(1.0, max(0.0, 1.0 - q))


def chi_square_critical(df: int, alpha: float) -> float:
    """Правохвостовое критическое значение χ² для заданных df и alpha."""
    if df < 1 or not 0.0 < alpha < 1.0:
        raise ValueError("Степени свободы должны быть положительными, α — между 0 и 1.")
    target = 1.0 - alpha
    low, high = 0.0, max(1.0, float(df))
    while _regularized_gamma_p(df / 2.0, high / 2.0) < target:
        high *= 2.0
    for _ in range(120):
        mid = (low + high) / 2.0
        if _regularized_gamma_p(df / 2.0, mid / 2.0) < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Вычисляет цепную дробь для регуляризованной бета-функции."""
    max_iter, eps, tiny = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        change = d * c
        h *= change
        if abs(change - 1.0) < eps:
            break
    return h


def _regularized_beta(x: float, a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        raise ValueError("Параметры бета-функции должны быть положительными.")
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0

    factor = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        value = factor * _beta_continued_fraction(a, b, x) / a
    else:
        value = 1.0 - factor * _beta_continued_fraction(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, value))


def f_critical(df_num: int, df_den: int, alpha: float) -> float:
    """Правохвостовое критическое значение F(df_num, df_den)."""
    if df_num < 1 or df_den < 1 or not 0.0 < alpha < 1.0:
        raise ValueError("Степени свободы должны быть положительными, α — между 0 и 1.")

    target = 1.0 - alpha
    lo, hi = 0.0, 1.0
    a, b = df_num / 2.0, df_den / 2.0
    for _ in range(120):
        mid = (lo + hi) / 2.0
        if _regularized_beta(mid, a, b) < target:
            lo = mid
        else:
            hi = mid
    beta_quantile = (lo + hi) / 2.0
    if beta_quantile >= 1.0:
        return float("inf")
    return (df_den * beta_quantile) / (df_num * (1.0 - beta_quantile))


def pearson_correlation(first: Sequence[float], second: Sequence[float]) -> float:
    """Коэффициент линейной корреляции Пирсона."""
    if len(first) != len(second) or len(first) < 2:
        raise InputDataError("Для корреляции нужны выборки одинаковой длины (минимум два значения).")
    n = len(first)
    mean_a = sum(first) / n
    mean_b = sum(second) / n
    centered_a = [x - mean_a for x in first]
    centered_b = [y - mean_b for y in second]
    sum_a = sum(x * x for x in centered_a)
    sum_b = sum(y * y for y in centered_b)
    if sum_a <= 0 or sum_b <= 0:
        raise InputDataError("Корреляция не определена для выборки с нулевой дисперсией.")
    covariance_sum = sum(x * y for x, y in zip(centered_a, centered_b))
    # Коэффициент Пирсона нормирует совместное отклонение на разброс обеих выборок.
    # Поэтому результат всегда лежит в диапазоне от -1 до +1.
    return covariance_sum / math.sqrt(sum_a * sum_b)


def solve_linear_system(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float]:
    """Решает квадратную систему уравнений методом исключения с выбором pivot."""
    size = len(vector)
    if len(matrix) != size or any(len(row) != size for row in matrix):
        raise ValueError("Размеры матрицы и вектора не согласованы.")

    work = [list(row) + [float(vector[i])] for i, row in enumerate(matrix)]
    for col in range(size):
        pivot_row = max(range(col, size), key=lambda row: abs(work[row][col]))
        if abs(work[pivot_row][col]) < 1e-12:
            raise ValueError("Матрица вырождена: коэффициенты регрессии определить нельзя.")
        work[col], work[pivot_row] = work[pivot_row], work[col]

        pivot = work[col][col]
        for j in range(col, size + 1):
            work[col][j] /= pivot
        for row in range(size):
            if row == col:
                continue
            multiplier = work[row][col]
            for j in range(col, size + 1):
                work[row][j] -= multiplier * work[col][j]

    return [work[i][size] for i in range(size)]


def parse_regression_table(raw: str) -> tuple[list[list[float]], list[float]]:
    """Читает строки вида x1 x2 ... y; последний столбец трактуется как Y."""
    rows = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(rows) < 2:
        raise InputDataError("Введите минимум две строки наблюдений.")

    matrix: list[list[float]] = []
    width: int | None = None
    for line_number, line in enumerate(rows, start=1):
        try:
            values = [float(token) for token in line.replace(",", " ").replace(";", " ").split()]
        except ValueError as exc:
            raise InputDataError(f"Строка {line_number}: найдено нечисловое значение.") from exc
        if not all(math.isfinite(value) for value in values):
            raise InputDataError(f"Строка {line_number}: значения должны быть конечными числами.")
        if len(values) < 2:
            raise InputDataError(f"Строка {line_number}: нужно хотя бы одно X и одно Y.")
        if width is None:
            width = len(values)
        elif len(values) != width:
            raise InputDataError("Во всех строках должно быть одинаковое число столбцов.")
        matrix.append(values)

    return [row[:-1] for row in matrix], [row[-1] for row in matrix]


def fit_least_squares(x_rows: Sequence[Sequence[float]], y_values: Sequence[float]) -> RegressionFit:
    """Оценивает линейную модель методом наименьших квадратов."""
    observations = len(y_values)
    if observations == 0 or len(x_rows) != observations:
        raise InputDataError("Количество строк факторов и значений Y не совпадает.")
    factor_count = len(x_rows[0])
    if factor_count == 0 or any(len(row) != factor_count for row in x_rows):
        raise InputDataError("Некорректная матрица факторов.")
    if observations < factor_count + 2:
        raise InputDataError(
            f"Недостаточно опытов: k = {observations}, требуется минимум n + 2 = {factor_count + 2}."
        )

    dimension = factor_count + 1
    normal_matrix = [[0.0] * dimension for _ in range(dimension)]
    right_vector = [0.0] * dimension

    for factors, response in zip(x_rows, y_values):
        design_row = [1.0, *factors]
        for i in range(dimension):
            right_vector[i] += design_row[i] * response
            for j in range(dimension):
                normal_matrix[i][j] += design_row[i] * design_row[j]

    # Для МНК составляю нормальные уравнения XᵀX·a = XᵀY.
    # Решаю их отдельно, чтобы получить коэффициенты модели без сторонних библиотек.
    coefficients = solve_linear_system(normal_matrix, right_vector)
    predicted = [
        coefficients[0] + sum(coefficients[j + 1] * row[j] for j in range(factor_count))
        for row in x_rows
    ]
    residual_sum = sum((actual - estimate) ** 2 for actual, estimate in zip(y_values, predicted))
    return RegressionFit(
        original_x=[list(row) for row in x_rows],
        fit_x=[list(row) for row in x_rows],
        y=list(y_values),
        predicted=predicted,
        coefficients=coefficients,
        residual_sum=residual_sum,
    )


def apply_nonlinearity(value: float, kind: str) -> float:
    if kind == "z^2":
        return value**2
    if kind == "z^3":
        return value**3
    if kind == "sqrt(z)":
        if value < 0:
            raise InputDataError("Преобразование sqrt(z) определено только для z ≥ 0.")
        return math.sqrt(value)
    if kind == "ln(z)":
        if value <= 0:
            raise InputDataError("Преобразование ln(z) определено только для z > 0.")
        return math.log(value)
    raise InputDataError("Выбран неизвестный тип нелинейного преобразования.")


def fit_nonlinear_model(
    x_rows: Sequence[Sequence[float]], y_values: Sequence[float], kind: str
) -> RegressionFit:
    """Преобразует последний фактор и оценивает модель с преобразованным Z."""
    transformed_rows: list[list[float]] = []
    for row in x_rows:
        changed = list(row)
        changed[-1] = apply_nonlinearity(changed[-1], kind)
        transformed_rows.append(changed)
    # Сначала преобразую выбранный фактор, а затем применяю тот же метод МНК.
    # Так нелинейная зависимость становится линейной относительно коэффициентов модели.
    fit = fit_least_squares(transformed_rows, y_values)
    fit.original_x = [list(row) for row in x_rows]
    fit.transformed = kind
    return fit


# ============================================================================
# ГРАФИЧЕСКОЕ ПРИЛОЖЕНИЕ
# ============================================================================


class MathematicalModelingApp:
    """Tkinter-интерфейс для выполнения лабораторных работ №1–9."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Лабораторные работы — математическое моделирование")
        self.root.geometry("1280x820")
        self.root.minsize(1000, 680)

        # Цвета собраны в одном месте, чтобы оформление можно было менять централизованно.
        self.colors = {
            "app": "#101820",
            "sidebar": "#151f29",
            "panel": "#1b2935",
            "panel_alt": "#223341",
            "input": "#111b24",
            "border": "#344958",
            "text": "#e5edf3",
            "muted": "#9aafbd",
            "accent": "#24a6a0",
            "accent_hover": "#35c2b9",
            "accent_dark": "#173e42",
            "orange": "#e9a15b",
            "plot": "#14212b",
        }
        self.style = ttk.Style(self.root)
        self._configure_styles()

        self.sample: SampleSummary | None = None
        self.grouped: GroupedSample | None = None
        self.probabilities: list[float] | None = None

        self.linear_fit: RegressionFit | None = None
        self.nonlinear_fit: RegressionFit | None = None

        self.pages: list[ttk.Frame] = []
        self.nav_buttons: list[ttk.Button] = []
        self.current_page_index: int | None = None
        self.page_titles = [
            "Эмпирическое распределение",
            "Асимметрия и эксцесс",
            "Теоретические вероятности",
            "Критерий согласия Пирсона",
            "Сравнение дисперсий Фишера",
            "Корреляционный анализ",
            "Линейная регрессия",
            "Нелинейная регрессия",
            "Проверка адекватности модели",
        ]
        self.page_descriptions = [
            "Формирование интервального ряда и первичный статистический анализ выборки.",
            "Оценка формы эмпирического распределения по коэффициентам A и E.",
            "Расчёт вероятностей попадания нормальной случайной величины в интервалы.",
            "Сопоставление эмпирических и теоретических частот по критерию χ².",
            "Проверка гипотезы о равенстве дисперсий двух выборок.",
            "Оценка направления и тесноты линейной связи между переменными.",
            "Построение линейной модели методом наименьших квадратов.",
            "Построение модели после преобразования выбранного фактора.",
            "Сравнение характеристик регрессии с критическим значением Фишера.",
        ]

        self._create_notebook()

    def _configure_styles(self) -> None:
        """Настраиваю единый тёмный стиль инженерного рабочего места."""
        c = self.colors
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass

        self.root.configure(bg=c["app"])
        self.root.option_add("*Font", ("Segoe UI", 10))
        self.style.configure("TFrame", background=c["panel"])
        self.style.configure("App.TFrame", background=c["app"])
        self.style.configure("Header.TFrame", background=c["app"])
        self.style.configure("Sidebar.TFrame", background=c["sidebar"])
        self.style.configure("Content.TFrame", background=c["app"])
        self.style.configure("Page.TFrame", background=c["panel"], padding=14)
        self.style.configure("TLabel", background=c["panel"], foreground=c["text"], font=("Segoe UI", 10))
        self.style.configure("HeaderTitle.TLabel", background=c["app"], foreground=c["text"], font=("Segoe UI Semibold", 18))
        self.style.configure("HeaderSub.TLabel", background=c["app"], foreground=c["muted"], font=("Segoe UI", 9))
        self.style.configure("Brand.TLabel", background=c["accent_dark"], foreground=c["accent_hover"], padding=(10, 6), font=("Segoe UI Semibold", 9))
        self.style.configure("SidebarTitle.TLabel", background=c["sidebar"], foreground=c["muted"], font=("Segoe UI Semibold", 9))
        self.style.configure("Group.TLabel", background=c["sidebar"], foreground=c["muted"], font=("Segoe UI Semibold", 8))
        self.style.configure("PageTitle.TLabel", background=c["app"], foreground=c["text"], font=("Segoe UI Semibold", 15))
        self.style.configure("PageDesc.TLabel", background=c["app"], foreground=c["muted"], font=("Segoe UI", 9))
        self.style.configure("Section.TLabel", background=c["panel"], foreground=c["accent_hover"], font=("Segoe UI Semibold", 10))
        self.style.configure("Hint.TLabel", background=c["panel"], foreground=c["muted"], font=("Segoe UI", 9, "italic"))
        self.style.configure("Result.TLabel", background=c["panel_alt"], foreground=c["text"], padding=12, relief="solid", borderwidth=1, font=("Consolas", 10))
        self.style.configure("Statusbar.TFrame", background=c["sidebar"])
        self.style.configure("Status.TLabel", background=c["sidebar"], foreground=c["muted"], font=("Segoe UI", 9))

        self.style.configure(
            "TButton", background=c["panel_alt"], foreground=c["text"],
            padding=(12, 8), borderwidth=0, font=("Segoe UI Semibold", 9),
        )
        self.style.map(
            "TButton",
            background=[("active", c["border"]), ("disabled", c["panel"])],
            foreground=[("disabled", c["muted"])],
        )
        self.style.configure("Primary.TButton", background=c["accent"], foreground="#071819", padding=(14, 9), font=("Segoe UI Semibold", 9))
        self.style.map("Primary.TButton", background=[("active", c["accent_hover"])], foreground=[("active", "#071819")])
        self.style.configure("Nav.TButton", background=c["sidebar"], foreground=c["muted"], anchor="w", padding=(12, 10), font=("Segoe UI", 9), borderwidth=0)
        self.style.map("Nav.TButton", background=[("active", c["panel_alt"])], foreground=[("active", c["text"])])
        self.style.configure("NavSelected.TButton", background=c["accent_dark"], foreground=c["accent_hover"], anchor="w", padding=(12, 10), font=("Segoe UI Semibold", 9), borderwidth=0)
        self.style.map("NavSelected.TButton", background=[("active", c["accent_dark"])], foreground=[("active", c["accent_hover"])])

        self.style.configure("TEntry", fieldbackground=c["input"], foreground=c["text"], insertcolor=c["text"], padding=6)
        self.style.configure("TCombobox", fieldbackground=c["input"], background=c["panel_alt"], foreground=c["text"], arrowcolor=c["accent_hover"], padding=5)
        self.style.map("TCombobox", fieldbackground=[("readonly", c["input"])], foreground=[("readonly", c["text"])])
        self.style.configure("Engineering.Treeview", background=c["input"], fieldbackground=c["input"], foreground=c["text"], rowheight=28, borderwidth=0, relief="flat", font=("Segoe UI", 9))
        self.style.configure("Engineering.Treeview.Heading", background=c["panel_alt"], foreground=c["accent_hover"], relief="flat", padding=(8, 8), font=("Segoe UI Semibold", 9))
        try:
            self.style.layout("Engineering.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
        except tk.TclError:
            pass
        self.style.map("Engineering.Treeview", background=[("selected", c["accent_dark"])], foreground=[("selected", c["text"])])

    def _style_page_widgets(self, parent: tk.Widget) -> None:
        """Подгоняю обычные Tk-поля и кнопки под общий стиль приложения."""
        c = self.colors
        for child in parent.winfo_children():
            if isinstance(child, tk.Text):
                child.configure(
                    background=c["input"], foreground=c["text"], insertbackground=c["accent_hover"],
                    selectbackground=c["accent_dark"], selectforeground=c["text"],
                    relief="flat", borderwidth=0, padx=10, pady=8,
                    highlightthickness=1, highlightbackground=c["border"], highlightcolor=c["accent"],
                    font=("Consolas", 10), wrap="word",
                )
            elif isinstance(child, ttk.Treeview):
                child.configure(style="Engineering.Treeview")
            elif isinstance(child, ttk.Button):
                label = child.cget("text").lower()
                if any(word in label for word in ("рассчитать", "вычислить", "проверить", "оценить", "построить")):
                    child.configure(style="Primary.TButton")
            self._style_page_widgets(child)

    def _style_plot(self, figure, axis) -> None:
        """Оформляю график в тех же цветах, что и остальную рабочую область."""
        c = self.colors
        figure.patch.set_facecolor(c["panel"])
        axis.set_facecolor(c["plot"])
        axis.tick_params(colors=c["muted"], labelsize=8)
        axis.xaxis.label.set_color(c["text"])
        axis.yaxis.label.set_color(c["text"])
        axis.title.set_color(c["text"])
        for spine in axis.spines.values():
            spine.set_color(c["border"])
        axis.grid(color=c["border"], linestyle="--", linewidth=0.7, alpha=0.65)


    # ------------------------------------------------------------------ Общие UI-утилиты
    @staticmethod
    def _clear_tree(tree: ttk.Treeview) -> None:
        for item in tree.get_children():
            tree.delete(item)

    @staticmethod
    def _make_tree(parent, columns, headings, widths, height=8):
        tree = ttk.Treeview(parent, columns=columns, show="headings", height=height, style="Engineering.Treeview")
        for key, heading, width in zip(columns, headings, widths):
            tree.heading(key, text=heading)
            tree.column(key, width=width, anchor=tk.CENTER)
        return tree

    @staticmethod
    def _put_text(label: ttk.Label, text: str) -> None:
        # Пустую карточку результата не показываю: она появляется только после расчёта.
        label.configure(text=text, style="Result.TLabel" if text.strip() else "TLabel")

    def _show_error(self, title: str, error: Exception) -> None:
        messagebox.showerror(title, str(error), parent=self.root)

    def _get_sample(self) -> tuple[SampleSummary, GroupedSample] | None:
        if self.sample is None or self.grouped is None:
            messagebox.showwarning(
                "Нет исходных данных",
                "Сначала введите выборку и выполните расчёт на вкладке «Лабораторная №1».",
                parent=self.root,
            )
            return None
        return self.sample, self.grouped

    # ------------------------------------------------------------------ Создание вкладок
    def _create_notebook(self) -> None:
        """Создаю рабочее место: навигация слева, выбранная лабораторная справа."""
        # Простая рабочая область без декоративной шапки.
        workspace = ttk.Frame(self.root, style="App.TFrame")
        workspace.pack(fill=tk.BOTH, expand=True)

        sidebar = ttk.Frame(workspace, style="Sidebar.TFrame", width=224, padding=(10, 14))
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(16, 12), pady=12)
        sidebar.pack_propagate(False)
        short_names = [
            "Эмпирическое распр.", "Асимметрия / эксцесс", "Теор. вероятности",
            "Критерий Пирсона", "Критерий Фишера", "Корреляции",
            "Линейная регрессия", "Нелинейная регрессия", "Адекватность модели",
        ]
        builders: list[Callable] = [
            self._build_lab1, self._build_lab2, self._build_lab3,
            self._build_lab4, self._build_lab5, self._build_lab6,
            self._build_lab7, self._build_lab8, self._build_lab9,
        ]
        for index in range(9):
            button = ttk.Button(
                sidebar,
                text=f"{index + 1:02d}   {short_names[index]}",
                style="Nav.TButton",
                command=lambda number=index: self._show_page(number),
            )
            button.pack(fill=tk.X, pady=2)
            self.nav_buttons.append(button)

        content = ttk.Frame(workspace, style="Content.TFrame")
        content.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 16), pady=(4, 12))
        self.page_heading = ttk.Label(content, text="", style="PageTitle.TLabel")
        self.page_heading.pack(anchor=tk.W, padx=4, pady=(8, 2))
        self.page_description = ttk.Label(content, text="", style="PageDesc.TLabel")
        self.page_description.pack(anchor=tk.W, padx=4, pady=(0, 12))
        self.page_host = ttk.Frame(content, style="Content.TFrame")
        self.page_host.pack(fill=tk.BOTH, expand=True)

        # Создаю все страницы заранее: так сохраняются введённые данные при переключении.
        for builder in builders:
            page = ttk.Frame(self.page_host, style="Page.TFrame")
            builder(page)
            self._style_page_widgets(page)
            self.pages.append(page)

        self.status_label = ttk.Label(content, text="Выберите лабораторную.", style="PageDesc.TLabel")
        self.status_label.pack(anchor=tk.W, padx=4, pady=(0, 6))

        self._show_page(0)

    def _show_page(self, index: int) -> None:
        """Показываю выбранную лабораторную и подсвечиваю её в навигации."""
        if self.current_page_index is not None:
            self.pages[self.current_page_index].pack_forget()
        self.current_page_index = index
        self.pages[index].pack(fill=tk.BOTH, expand=True)
        self.page_heading.configure(text=f"ЛАБОРАТОРНАЯ РАБОТА  /  {index + 1:02d}   {self.page_titles[index]}")
        self.page_description.configure(text=self.page_descriptions[index])
        for number, button in enumerate(self.nav_buttons):
            button.configure(style="NavSelected.TButton" if number == index else "Nav.TButton")
        self.status_label.configure(text=f"Активный модуль: ЛР №{index + 1}  ·  {self.page_titles[index]}")

    def _build_lab1(self, parent) -> None:
        top = ttk.Frame(parent, padding=10)
        top.pack(fill=tk.X)
        ttk.Label(top, text="Введите значения (через пробел, запятую или с новой строки):").pack(anchor=tk.W)
        self.input_sample = tk.Text(top, height=5, width=100)
        self.input_sample.pack(fill=tk.X, pady=5)

        buttons = ttk.Frame(top)
        buttons.pack(fill=tk.X)
        ttk.Button(buttons, text="Рассчитать", command=self.calculate_lab1).pack(side=tk.LEFT, padx=5)
        ttk.Button(buttons, text="Сохранить в файл", command=self.save_sample).pack(side=tk.LEFT, padx=5)

        self.lab1_summary = ttk.Label(parent, text="", justify=tk.LEFT, font=("Consolas", 10), style="TLabel")
        self.lab1_summary.pack(anchor=tk.W, padx=10, pady=5)

        bottom = ttk.Frame(parent)
        bottom.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        self.lab1_tree = self._make_tree(
            bottom,
            ("interval", "count", "relative", "cumulative"),
            ("Границы интервала", "nᵢ", "nᵢ/n", "F(x)"),
            (230, 70, 90, 90),
            height=9,
        )
        self.lab1_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig1, self.ax1 = plt.subplots(figsize=(4.5, 3.3))
        self._style_plot(self.fig1, self.ax1)
        self.canvas1 = FigureCanvasTkAgg(self.fig1, master=bottom)
        self.canvas1.get_tk_widget().configure(background=self.colors["panel"], highlightthickness=0)
        self.canvas1.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def _build_lab2(self, parent) -> None:
        top = ttk.Frame(parent, padding=10)
        top.pack(fill=tk.X)
        ttk.Button(top, text="Взять данные из Лабораторной №1", command=self._confirm_sample).pack(side=tk.LEFT, padx=5)
        ttk.Button(top, text="Рассчитать A и E", command=self.calculate_lab2).pack(side=tk.LEFT, padx=5)
        self.lab2_result = ttk.Label(parent, text="", justify=tk.LEFT, font=("Consolas", 11), style="TLabel")
        self.lab2_result.pack(anchor=tk.W, padx=10, pady=10)

    def _build_lab3(self, parent) -> None:
        top = ttk.Frame(parent, padding=10)
        top.pack(fill=tk.X)
        ttk.Button(top, text="Взять данные из Лабораторной №1", command=self._confirm_sample).pack(side=tk.LEFT, padx=5)
        ttk.Button(top, text="Вычислить вероятности Pᵢ", command=self.calculate_lab3).pack(side=tk.LEFT, padx=5)
        self.lab3_result = ttk.Label(parent, text="", justify=tk.LEFT, font=("Consolas", 11), style="TLabel")
        self.lab3_result.pack(anchor=tk.W, padx=10, pady=10)

        self.lab3_tree = self._make_tree(
            parent,
            ("interval", "probability", "expected"),
            ("Границы интервала", "Теоретическая вероятность Pᵢ", "Ожидаемая частота n·Pᵢ"),
            (260, 230, 210),
            height=11,
        )
        self.lab3_tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

    def _build_lab4(self, parent) -> None:
        top = ttk.Frame(parent, padding=10)
        top.pack(fill=tk.X)
        ttk.Button(top, text="Взять данные из Лабораторной №1", command=self._confirm_sample).pack(side=tk.LEFT, padx=5)
        ttk.Button(top, text="Проверить по критерию χ²", command=self.calculate_lab4).pack(side=tk.LEFT, padx=5)
        ttk.Label(top, text="Уровень значимости α:").pack(side=tk.LEFT, padx=(20, 5))
        self.chi_alpha = tk.StringVar(value="0.05")
        ttk.Combobox(
            top, textvariable=self.chi_alpha,
            values=["0.01", "0.025", "0.05", "0.95", "0.975", "0.99"],
            width=8, state="readonly",
        ).pack(side=tk.LEFT)

        self.lab4_result = ttk.Label(parent, text="", justify=tk.LEFT, font=("Consolas", 11), style="TLabel")
        self.lab4_result.pack(anchor=tk.W, padx=10, pady=10)
        self.lab4_tree = self._make_tree(
            parent,
            ("interval", "observed", "prob", "expected", "term"),
            ("Границы", "nᵢ (эмп.)", "Pᵢ (теор.)", "n·Pᵢ", "Слагаемое χ²"),
            (180, 95, 105, 105, 190),
            height=10,
        )
        self.lab4_tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

    def _build_lab5(self, parent) -> None:
        top = ttk.Frame(parent, padding=10)
        top.pack(fill=tk.X)
        ttk.Button(top, text="Рассчитать критерий Фишера", command=self.calculate_lab5).pack(side=tk.LEFT, padx=5)
        ttk.Label(top, text="Уровень значимости α:").pack(side=tk.LEFT, padx=(20, 5))
        self.fisher_alpha = tk.StringVar(value="0.05")
        ttk.Combobox(top, textvariable=self.fisher_alpha, values=["0.05", "0.01"], width=6, state="readonly").pack(side=tk.LEFT)

        inputs = ttk.Frame(parent, padding=10)
        inputs.pack(fill=tk.X)
        ttk.Label(inputs, text="Выборка X:").grid(row=0, column=0, sticky=tk.W)
        ttk.Label(inputs, text="Выборка Y:").grid(row=0, column=1, sticky=tk.W)
        self.input_x5 = tk.Text(inputs, height=5, width=48)
        self.input_y5 = tk.Text(inputs, height=5, width=48)
        self.input_x5.grid(row=1, column=0, padx=(0, 10), pady=3)
        self.input_y5.grid(row=1, column=1, pady=3)
        ttk.Label(parent, text="Введите значения через пробел, запятую или с новой строки", font=("Arial", 9, "italic")).pack(anchor=tk.W, padx=10)
        self.lab5_result = ttk.Label(parent, text="", justify=tk.LEFT, font=("Consolas", 11), style="TLabel")
        self.lab5_result.pack(anchor=tk.W, padx=10, pady=10)

    def _build_lab6(self, parent) -> None:
        top = ttk.Frame(parent, padding=10)
        top.pack(fill=tk.X)
        ttk.Button(top, text="Рассчитать корреляции", command=self.calculate_lab6).pack(side=tk.LEFT, padx=5)
        inputs = ttk.Frame(parent, padding=10)
        inputs.pack(fill=tk.X)
        fields = []
        for col, letter in enumerate(("X", "Y", "Z")):
            ttk.Label(inputs, text=f"Выборка {letter}:").grid(row=0, column=col, sticky=tk.W)
            widget = tk.Text(inputs, height=4, width=37)
            widget.grid(row=1, column=col, padx=5, pady=2)
            fields.append(widget)
        self.input_x6, self.input_y6, self.input_z6 = fields
        ttk.Label(parent, text="Длины выборок должны совпадать. Значения вводятся через пробел, запятую или с новой строки.", font=("Arial", 9, "italic")).pack(anchor=tk.W, padx=10)
        self.lab6_result = ttk.Label(parent, text="", justify=tk.LEFT, font=("Consolas", 11), style="TLabel")
        self.lab6_result.pack(anchor=tk.W, padx=10, pady=10)
        self.lab6_tree = self._make_tree(parent, ("pair", "correlation"), ("Пара величин", "Коэффициент корреляции"), (220, 240), height=5)
        self.lab6_tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

    def _build_lab7(self, parent) -> None:
        top = ttk.Frame(parent, padding=10)
        top.pack(fill=tk.X)
        ttk.Label(top, text="Введите таблицу: каждая строка — значения факторов X и последним — Y (через пробел/запятую).").pack(anchor=tk.W)
        self.input_reg7 = tk.Text(top, height=8, width=100)
        self.input_reg7.pack(fill=tk.X, pady=5)
        ttk.Button(top, text="Рассчитать линейную регрессию", command=self.calculate_lab7).pack(anchor=tk.W, padx=5)
        self.lab7_result = ttk.Label(parent, text="", justify=tk.LEFT, font=("Consolas", 11), style="TLabel")
        self.lab7_result.pack(anchor=tk.W, padx=10, pady=5)
        bottom = ttk.Frame(parent)
        bottom.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        self.lab7_tree = self._make_tree(bottom, ("number", "factors", "actual", "predicted"), ("№", "X (факторы)", "Y (опыт)", "Yₚ (модель)"), (45, 280, 100, 110), height=8)
        self.lab7_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.fig7, self.ax7 = plt.subplots(figsize=(4.5, 3.3))
        self._style_plot(self.fig7, self.ax7)
        self.canvas7 = FigureCanvasTkAgg(self.fig7, master=bottom)
        self.canvas7.get_tk_widget().configure(background=self.colors["panel"], highlightthickness=0)
        self.canvas7.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def _build_lab8(self, parent) -> None:
        top = ttk.Frame(parent, padding=10)
        top.pack(fill=tk.X)
        ttk.Label(top, text="Введите таблицу: каждая строка — значения факторов X и последним — Y.").pack(anchor=tk.W)
        self.input_reg8 = tk.Text(top, height=8, width=100)
        self.input_reg8.pack(fill=tk.X, pady=5)
        controls = ttk.Frame(top)
        controls.pack(fill=tk.X)
        ttk.Button(controls, text="Взять таблицу из ЛР №7", command=self.copy_lab7_data).pack(side=tk.LEFT, padx=5)
        ttk.Label(controls, text="Вид нелинейности:").pack(side=tk.LEFT, padx=(20, 5))
        self.nonlinear_kind = tk.StringVar(value="z^3")
        ttk.Combobox(controls, textvariable=self.nonlinear_kind, values=["z^2", "z^3", "sqrt(z)", "ln(z)"], width=10, state="readonly").pack(side=tk.LEFT)
        ttk.Button(controls, text="Рассчитать нелинейную регрессию", command=self.calculate_lab8).pack(side=tk.LEFT, padx=5)
        self.lab8_result = ttk.Label(parent, text="", justify=tk.LEFT, font=("Consolas", 11), style="TLabel")
        self.lab8_result.pack(anchor=tk.W, padx=10, pady=5)
        bottom = ttk.Frame(parent)
        bottom.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        self.lab8_tree = self._make_tree(bottom, ("number", "factors", "actual", "predicted"), ("№", "X (факторы)", "Y (опыт)", "Yₚ (модель)"), (45, 280, 100, 110), height=8)
        self.lab8_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.fig8, self.ax8 = plt.subplots(figsize=(4.5, 3.3))
        self._style_plot(self.fig8, self.ax8)
        self.canvas8 = FigureCanvasTkAgg(self.fig8, master=bottom)
        self.canvas8.get_tk_widget().configure(background=self.colors["panel"], highlightthickness=0)
        self.canvas8.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def _build_lab9(self, parent) -> None:
        top = ttk.Frame(parent, padding=10)
        top.pack(fill=tk.X)
        ttk.Button(top, text="Оценить обе модели (ЛР №7 и №8)", command=self.calculate_lab9).pack(side=tk.LEFT, padx=5)
        ttk.Label(top, text="Уровень значимости α:").pack(side=tk.LEFT, padx=(20, 5))
        self.adequacy_alpha = tk.StringVar(value="0.05")
        ttk.Combobox(top, textvariable=self.adequacy_alpha, values=["0.05", "0.01"], width=6, state="readonly").pack(side=tk.LEFT)
        self.lab9_result = ttk.Label(parent, text="", justify=tk.LEFT, font=("Consolas", 11), style="TLabel")
        self.lab9_result.pack(anchor=tk.W, padx=10, pady=10)

    # ------------------------------------------------------------------ ЛР №1
    def calculate_lab1(self) -> None:
        # ЛР1: этот метод связывает ввод из окна с расчётным ядром и заполняет таблицу/график.
        try:
            values = parse_numbers(self.input_sample.get("1.0", tk.END), minimum=2)
            summary = describe_sample(values)
            grouped = make_grouped_sample(values)
        except (InputDataError, ValueError) as error:
            self._show_error("Не удалось выполнить расчёт", error)
            return

        self.sample, self.grouped = summary, grouped
        self.probabilities = None
        self._clear_tree(self.lab1_tree)

        for index, count in enumerate(grouped.counts):
            left, right = grouped.edges[index:index + 2]
            interval = f"[{left:.3f}; {right:.3f}]" if index == len(grouped.counts) - 1 else f"[{left:.3f}; {right:.3f})"
            self.lab1_tree.insert("", tk.END, values=(interval, count, f"{grouped.relative[index]:.4f}", f"{grouped.cumulative[index]:.4f}"))

        self._put_text(self.lab1_summary, (
            f"n = {summary.count}\n"
            f"Выборочная средняя x̄ = {summary.mean:.4f}\n"
            f"Среднее квадратичное отклонение δx = {summary.std:.4f}\n"
            f"Оценка дисперсии D = {summary.variance:.4f}\n"
            f"Размах R = {max(values) - min(values):.4f}; число интервалов m = {len(grouped.counts)}"
        ))
        self._draw_histogram()

    def _draw_histogram(self) -> None:
        if self.grouped is None:
            return
        self.ax1.clear()
        labels = []
        for index in range(len(self.grouped.counts)):
            left, right = self.grouped.edges[index:index + 2]
            closing = "]" if index == len(self.grouped.counts) - 1 else ")"
            labels.append(f"[{left:.2f}; {right:.2f}{closing}")
        self.ax1.bar(range(len(labels)), self.grouped.relative, color=self.colors["accent"], edgecolor=self.colors["accent_hover"])
        self.ax1.set_xticks(range(len(labels)))
        self.ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        self.ax1.set_xlabel("Интервалы значений x")
        self.ax1.set_ylabel("Относительная частота nᵢ/n")
        self.ax1.set_title("Гистограмма эмпирического распределения")
        self._style_plot(self.fig1, self.ax1)
        self.fig1.tight_layout()
        self.canvas1.draw_idle()

    def save_sample(self) -> None:
        if self.sample is None:
            messagebox.showwarning("Нет данных", "Сначала выполните расчёт на вкладке №1.", parent=self.root)
            return
        try:
            with open("data.txt", "w", encoding="utf-8") as file:
                file.write(f"{self.sample.count}\n")
                file.writelines(f"{value:.12g}\n" for value in self.sample.values)
        except OSError as error:
            self._show_error("Ошибка сохранения", error)
            return
        messagebox.showinfo("Готово", "Исходная выборка сохранена в файле data.txt.", parent=self.root)

    def _confirm_sample(self) -> bool:
        if self._get_sample() is None:
            return False
        return True

    # ------------------------------------------------------------------ ЛР №2
    def calculate_lab2(self) -> None:
        # ЛР2: использую уже рассчитанные в ЛР1 параметры и оцениваю форму выборки по A и E.
        if not self._confirm_sample():
            return
        assert self.sample is not None
        try:
            asymmetry, excess = skewness_and_excess(self.sample)
        except InputDataError as error:
            self._show_error("Расчёт невозможен", error)
            return

        # Порог 0.5 сохранён из предоставленной реализации, поскольку отдельное
        # текстовое задание ЛР №2 в текущих материалах отсутствует.
        close_a = abs(asymmetry) < 0.5
        close_e = abs(excess) < 0.5
        verdict_a = "близко к 0" if close_a else "существенно отличается от 0"
        verdict_e = "близко к 0" if close_e else "существенно отличается от 0"
        conclusion = (
            "Гипотеза о нормальности распределения ПРИНИМАЕТСЯ."
            if close_a and close_e
            else "Гипотеза о нормальности распределения ОТВЕРГАЕТСЯ."
        )
        self._put_text(self.lab2_result, (
            f"n = {self.sample.count}\n"
            f"x̄ = {self.sample.mean:.4f}\n"
            f"δx = {self.sample.std:.4f}\n\n"
            f"Коэффициент асимметрии A = {asymmetry:.4f} ({verdict_a})\n"
            f"Эксцесс E = {excess:.4f} ({verdict_e})\n\n"
            f"Для теоретического нормального закона: A = 0, E = 0.\n"
            f"{conclusion}"
        ))

    # ------------------------------------------------------------------ ЛР №3
    def calculate_lab3(self) -> None:
        # ЛР3: беру интервалы из ЛР1 и нахожу теоретическую вероятность для каждого из них.
        if not self._confirm_sample():
            return
        assert self.sample is not None and self.grouped is not None
        try:
            # Для таблицы ЛР3 показываем вероятности на конечных интервалах,
            # заданных в ЛР1. Отдельно указываем, что эти интервалы не включают
            # хвосты нормального закона. Ожидаемые частоты n·P_i добавлены
            # отдельным столбцом, как обсуждалось в предыдущей переписке.
            probs = interval_probabilities(self.grouped, self.sample, include_tails=False)
        except InputDataError as error:
            self._show_error("Расчёт невозможен", error)
            return

        self.probabilities = probs
        self._clear_tree(self.lab3_tree)
        for index, probability in enumerate(probs):
            left, right = self.grouped.edges[index:index + 2]
            closing = "]" if index == len(probs) - 1 else ")"
            interval = f"[{left:.3f}; {right:.3f}{closing}"
            self.lab3_tree.insert("", tk.END, values=(interval, f"{probability:.6f}", f"({self.sample.count * probability:.4f})"))

        total = sum(probs)
        tail_probability = max(0.0, 1.0 - total)
        summary_text = (
            f"x̄ = {self.sample.mean:.4f},   δx = {self.sample.std:.4f}\n"
            f"Сумма Pᵢ по конечным интервалам = {total:.6f}\n"
            f"Неучтённая вероятность за пределами выборки = {tail_probability:.6f}"
        )
        self._put_text(self.lab3_result, summary_text)

        # Результаты ЛР3 автоматически дублируются в консоль и файл.
        # В сам файл попадают только данные расчёта; строка с именем/путём
        # сохранения выводится исключительно в консоль.
        report_lines = [
            "Лабораторная работа №3. Теоретические вероятности",
            f"n = {self.sample.count}",
            f"x̄ = {self.sample.mean:.4f},   δx = {self.sample.std:.4f}",
            f"Сумма Pᵢ по конечным интервалам = {total:.6f}",
            f"Неучтённая вероятность за пределами выборки = {tail_probability:.6f}",
            "",
            f"{'Границы интервала':>28} | {'Pᵢ':>12} | {'Ожидаемая частота n·Pᵢ':>26}",
            "-" * 74,
        ]
        for index, probability in enumerate(probs):
            left, right = self.grouped.edges[index:index + 2]
            closing = "]" if index == len(probs) - 1 else ")"
            interval = f"[{left:.3f}; {right:.3f}{closing}"
            expected_value = self.sample.count * probability
            report_lines.append(
                f"{interval:>28} | {probability:>12.6f} | {f'({expected_value:.4f})':>26}"
            )
        report_lines.append("-" * 74)
        report_lines.append(
            f"{'Сумма':>28} | {total:>12.6f} | {f'({self.sample.count * total:.4f})':>26}"
        )

        report_text = "\n".join(report_lines) + "\n"
        print(report_text, end="")
        result_path = Path(__file__).resolve().parent / "МатМоделирование_частоты.txt"
        try:
            result_path.write_text(report_text, encoding="utf-8")
        except OSError as error:
            self._show_error("Не удалось сохранить результаты ЛР3", error)
        else:
            # Адрес файла намеренно не записывается в сам файл.
            print(f"Файл с результатами сохранён: {result_path}")

    # ------------------------------------------------------------------ ЛР №4
    def calculate_lab4(self) -> None:
        # ЛР4: сравниваю эмпирические частоты с ожидаемыми по нормальному закону.
        if not self._confirm_sample():
            return
        assert self.sample is not None and self.grouped is not None
        if self.sample.std == 0:
            self._show_error("Расчёт невозможен", InputDataError("При нулевом СКО нормальный закон не определён."))
            return

        try:
            alpha = float(self.chi_alpha.get())
            # Для проверки согласия категории должны покрывать всю числовую ось.
            # Поэтому крайние интервалы учитывают оба хвоста нормального закона.
            probabilities = interval_probabilities(self.grouped, self.sample, include_tails=True)
            statistic, expected, contributions = pearson_statistic(self.grouped.counts, probabilities)
            # Степени свободы m - 1 оставлены такими, как в предоставленной
            # программе. Если методичка требует учитывать оценку двух параметров
            # нормального закона, формулу нужно будет заменить на m - 3.
            degrees = len(self.grouped.counts) - 1
            critical = chi_square_critical(degrees, alpha)
        except (ValueError, InputDataError, OverflowError) as error:
            self._show_error("Не удалось рассчитать критерий χ²", error)
            return

        self._clear_tree(self.lab4_tree)
        for index, (probability, expectation, term) in enumerate(zip(probabilities, expected, contributions)):
            left, right = self.grouped.edges[index:index + 2]
            if index == 0:
                interval = f"(-∞; {right:.3f}]"
            elif index == len(probabilities) - 1:
                interval = f"[{left:.3f}; +∞)"
            else:
                interval = f"[{left:.3f}; {right:.3f})"
            self.lab4_tree.insert("", tk.END, values=(interval, self.grouped.counts[index], f"{probability:.5f}", f"{expectation:.4f}", f"{term:.4f}"))

        decision = "Гипотеза H₀ не отвергается." if statistic <= critical else "Гипотеза H₀ отвергается."
        self._put_text(self.lab4_result, (
            f"Число интервалов m = {len(probabilities)}\n"
            f"Число степеней свободы k = m − 1 = {degrees}\n"
            f"Уровень значимости α = {alpha:g}\n"
            f"ΣPᵢ = {sum(probabilities):.6f}\n\n"
            f"Расчётное значение χ² = {statistic:.4f}\n"
            f"Критическое значение χ²кр = {critical:.4f}\n\n"
            f"{decision}"
        ))

    # ------------------------------------------------------------------ ЛР №5
    def calculate_lab5(self) -> None:
        # ЛР5: большая выборочная дисперсия ставится в числитель отношения F.
        try:
            first = parse_numbers(self.input_x5.get("1.0", tk.END), minimum=2)
            second = parse_numbers(self.input_y5.get("1.0", tk.END), minimum=2)
            alpha = float(self.fisher_alpha.get())
            summary_x = describe_sample(first)
            summary_y = describe_sample(second)
        except (InputDataError, ValueError) as error:
            self._show_error("Некорректные данные", error)
            return

        if summary_x.variance == 0 and summary_y.variance == 0:
            self._show_error("Расчёт невозможен", InputDataError("Обе выборки имеют нулевую дисперсию."))
            return
        if summary_y.variance > summary_x.variance:
            larger, smaller = summary_y, summary_x
            larger_name = "Y"
        else:
            larger, smaller = summary_x, summary_y
            larger_name = "X"

        if smaller.variance == 0:
            ratio = float("inf")
        else:
            ratio = larger.variance / smaller.variance

        df_num = larger.count - 1
        df_den = smaller.count - 1
        critical = f_critical(df_num, df_den, alpha)
        conclusion = (
            "H₀ отвергается: дисперсии статистически различаются."
            if ratio > critical
            else "H₀ не отвергается: статистически значимого различия дисперсий не выявлено."
        )
        self._put_text(self.lab5_result, (
            f"Выборка X: n₁ = {summary_x.count}, x̄ = {summary_x.mean:.4f}, Sₓ² = {summary_x.variance:.4f}\n"
            f"Выборка Y: n₂ = {summary_y.count}, ȳ = {summary_y.mean:.4f}, Sᵧ² = {summary_y.variance:.4f}\n\n"
            f"Большая дисперсия: {larger_name}\n"
            f"Fрасч = {ratio:.4f}\n"
            f"Степени свободы: df₁ = {df_num}, df₂ = {df_den}\n"
            f"Уровень значимости α = {alpha:g}\n"
            f"Fкр = {critical:.4f}\n\n{conclusion}"
        ))

    # ------------------------------------------------------------------ ЛР №6
    @staticmethod
    def _correlation_strength(value: float) -> str:
        absolute = abs(value)
        if absolute < 0.3:
            return "связь слабая"
        if absolute < 0.5:
            return "связь умеренная"
        if absolute < 0.7:
            return "связь заметная"
        if absolute < 0.9:
            return "связь высокая"
        return "связь сильная"

    def calculate_lab6(self) -> None:
        # ЛР6: считаю три парные корреляции для X, Y и Z, чтобы увидеть направление связи.
        try:
            x_values = parse_numbers(self.input_x6.get("1.0", tk.END), minimum=3)
            y_values = parse_numbers(self.input_y6.get("1.0", tk.END), minimum=3)
            z_values = parse_numbers(self.input_z6.get("1.0", tk.END), minimum=3)
            if not (len(x_values) == len(y_values) == len(z_values)):
                raise InputDataError("Длины выборок X, Y и Z должны совпадать.")
            coefficients = {
                "r(X, Y)": pearson_correlation(x_values, y_values),
                "r(X, Z)": pearson_correlation(x_values, z_values),
                "r(Y, Z)": pearson_correlation(y_values, z_values),
            }
        except (InputDataError, ValueError) as error:
            self._show_error("Не удалось рассчитать корреляции", error)
            return

        for variable in (self.lab6_tree,):
            self._clear_tree(variable)
        for name, coefficient in coefficients.items():
            self.lab6_tree.insert("", tk.END, values=(name, f"{coefficient:.4f}"))

        def short_stats(name: str, values: list[float]) -> str:
            info = describe_sample(values)
            return f"{name}: среднее = {info.mean:.4f}, SКО = {info.std:.4f}"

        matrix = (
            "Матрица парных корреляций:\n"
            f"| 1.0000  {coefficients['r(X, Y)']:8.4f}  {coefficients['r(X, Z)']:8.4f} |\n"
            f"| {coefficients['r(X, Y)']:8.4f}  1.0000  {coefficients['r(Y, Z)']:8.4f} |\n"
            f"| {coefficients['r(X, Z)']:8.4f}  {coefficients['r(Y, Z)']:8.4f}  1.0000 |"
        )
        interpretations = "\n".join(f"{name} = {value:.4f}: {self._correlation_strength(value)}" for name, value in coefficients.items())
        self._put_text(self.lab6_result, (
            f"n = {len(x_values)}\n"
            f"{short_stats('X', x_values)}\n{short_stats('Y', y_values)}\n{short_stats('Z', z_values)}\n\n"
            f"{interpretations}\n\n{matrix}"
        ))

    # ------------------------------------------------------------------ ЛР №7–9: Регрессия
    def calculate_lab7(self) -> None:
        # ЛР7: по исходным наблюдениям оцениваю коэффициенты линейной регрессии методом МНК.
        try:
            x_rows, y_values = parse_regression_table(self.input_reg7.get("1.0", tk.END))
            fit = fit_least_squares(x_rows, y_values)
        except (InputDataError, ValueError) as error:
            self._show_error("Не удалось построить линейную регрессию", error)
            return

        self.linear_fit = fit
        self._render_regression(fit, self.lab7_tree, self.lab7_result, self.ax7, self.canvas7, "Линейная регрессия")
        # После новой линейной модели старая оценка адекватности нелинейной
        # модели остаётся самостоятельным результатом, если она была рассчитана.

    def copy_lab7_data(self) -> None:
        raw = self.input_reg7.get("1.0", tk.END).strip()
        if not raw:
            messagebox.showwarning("Нет данных", "Сначала введите таблицу на вкладке ЛР №7.", parent=self.root)
            return
        self.input_reg8.delete("1.0", tk.END)
        self.input_reg8.insert("1.0", raw)

    def calculate_lab8(self) -> None:
        # ЛР8: выбираю преобразование последнего фактора и повторно оцениваю коэффициенты МНК.
        try:
            x_rows, y_values = parse_regression_table(self.input_reg8.get("1.0", tk.END))
            kind = self.nonlinear_kind.get()
            fit = fit_nonlinear_model(x_rows, y_values, kind)
        except (InputDataError, ValueError) as error:
            self._show_error("Не удалось построить нелинейную регрессию", error)
            return

        self.nonlinear_fit = fit
        self._render_regression(fit, self.lab8_tree, self.lab8_result, self.ax8, self.canvas8, "Нелинейная регрессия")

    def _render_regression(
        self,
        fit: RegressionFit,
        tree: ttk.Treeview,
        label: ttk.Label,
        axis,
        canvas,
        chart_title: str,
    ) -> None:
        self._clear_tree(tree)
        for index, (factors, actual, predicted) in enumerate(zip(fit.original_x, fit.y, fit.predicted), start=1):
            factor_text = ", ".join(f"{value:.3f}" for value in factors)
            tree.insert("", tk.END, values=(index, factor_text, f"{actual:.4f}", f"{predicted:.4f}"))

        factor_count = len(fit.original_x[0])
        terms = [f"{fit.coefficients[0]:.4f}"]
        for index in range(factor_count):
            if fit.transformed and index == factor_count - 1:
                terms.append(f"{fit.coefficients[index + 1]:+.4f}·({fit.transformed} от x{index + 1})")
            else:
                terms.append(f"{fit.coefficients[index + 1]:+.4f}·x{index + 1}")
        equation = "Y = " + " ".join(terms)
        label_text = (
            f"k = {len(fit.y)} опытов, n = {factor_count} факторов\n"
            f"{equation}\n"
            f"Сумма квадратов отклонений Σ(Y − Yₚ)² = {fit.residual_sum:.4f}"
        )
        if fit.transformed:
            label_text = f"Тип преобразования последнего фактора: {fit.transformed}\n" + label_text
        self._put_text(label, label_text)

        axis.clear()
        self._style_plot(canvas.figure, axis)
        if factor_count == 1:
            x_values = [row[0] for row in fit.original_x]
            ordering = sorted(range(len(x_values)), key=lambda index: x_values[index])
            axis.scatter(x_values, fit.y, color=self.colors["accent_hover"], edgecolors=self.colors["text"], label="Опыт")
            axis.plot([x_values[i] for i in ordering], [fit.predicted[i] for i in ordering], color=self.colors["orange"], linewidth=2, label="Модель")
            axis.set_xlabel("x₁")
            axis.set_ylabel("Y")
            axis.legend()
        else:
            axis.scatter(fit.y, fit.predicted, color=self.colors["accent_hover"], edgecolors=self.colors["text"])
            low = min(min(fit.y), min(fit.predicted))
            high = max(max(fit.y), max(fit.predicted))
            if math.isclose(low, high):
                low -= 1.0
                high += 1.0
            axis.plot([low, high], [low, high], color=self.colors["orange"], linestyle="--", linewidth=2)
            axis.set_xlabel("Y (опыт)")
            axis.set_ylabel("Yₚ (модель)")
        axis.set_title(chart_title)
        axis.grid(alpha=0.4)
        canvas.figure.tight_layout()
        canvas.draw_idle()

    # ------------------------------------------------------------------ ЛР №9
    def calculate_lab9(self) -> None:
        # ЛР9: проверяю построенные модели по отношению расчётного и критического F.
        if self.linear_fit is None and self.nonlinear_fit is None:
            messagebox.showwarning("Нет моделей", "Сначала рассчитайте модель на вкладке ЛР №7 или №8.", parent=self.root)
            return
        alpha = float(self.adequacy_alpha.get())

        def evaluate(name: str, fit: RegressionFit) -> str:
            count = len(fit.y)
            average = sum(fit.y) / count
            residual = fit.residual_sum
            total = sum((value - average) ** 2 for value in fit.y)
            s_adequacy = residual / count
            s_response = total / count
            if s_adequacy <= 0:
                ratio = float("inf")
            else:
                ratio = s_response / s_adequacy
            # Формула степеней свободы и отношение S_y / S_ad сохранены
            # по исходной реализации; точное ТЗ к ЛР9 пока недоступно.
            df_num, df_den = count - 1, count
            critical = f_critical(df_num, df_den, alpha)
            verdict = (
                "Fрасч > Fкр: модель адекватна (по принятому в исходной программе правилу)."
                if ratio > critical
                else "Fрасч ≤ Fкр: модель не проходит проверку адекватности."
            )
            return (
                f"--- {name} ---\n"
                f"k = {count}\n"
                f"Sад = {s_adequacy:.4f}\n"
                f"Sᵧ = {s_response:.4f}\n"
                f"Fрасч = {ratio:.4f}\n"
                f"df₁ = {df_num}, df₂ = {df_den}, α = {alpha:g}\n"
                f"Fкр = {critical:.4f}\n{verdict}\n"
            )

        try:
            sections = []
            if self.linear_fit is not None:
                sections.append(evaluate("Линейная модель (ЛР №7)", self.linear_fit))
            else:
                sections.append("Линейная модель (ЛР №7): сначала выполните расчёт на вкладке ЛР №7.")
            if self.nonlinear_fit is not None:
                sections.append(evaluate("Нелинейная модель (ЛР №8)", self.nonlinear_fit))
            else:
                sections.append("Нелинейная модель (ЛР №8): сначала выполните расчёт на вкладке ЛР №8.")
        except (ValueError, OverflowError) as error:
            self._show_error("Не удалось оценить адекватность", error)
            return
        self._put_text(self.lab9_result, "\n".join(sections))


# ============================================================================
# ЗАПУСК
# ============================================================================


def main() -> None:
    root = tk.Tk()
    MathematicalModelingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
