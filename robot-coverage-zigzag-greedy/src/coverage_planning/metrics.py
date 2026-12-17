"""Метрики маршрута покрытия (этап 4, задача 3).

Определения взяты из плана (п. 1.5, 2.5, 3.3). Маршрут - список клеток (i, j),
шаги 4-соседние, первая клетка стартовая. Карта: 1 - свободная клетка, 0 - вне поля.

  L    = len(route) - 1                     длина пути, шагов
  K    = число смен направления шага        развороты (на 90 и на 180 градусов)
  K180 = число разворотов на 180 градусов   шаг противоположен предыдущему
  rho  = (L + 1 - N) / N                    доля повторных посещений от площади поля
  C    = |посещённые клетки поля| / N * 100 полнота покрытия, %
  T    = L * t_step + K * t_turn            условное время
  E    = alpha * L + beta * K               условный расход топлива

Параметры по умолчанию (п. 2.5): t_step = 1, t_turn = 2, alpha = 1, beta = 3.
Для неполного маршрута rho может быть отрицательной (L + 1 < N): метрика
имеет смысл только для маршрутов с C = 100 %.
"""
import numpy as np

T_STEP, T_TURN = 1.0, 2.0
ALPHA, BETA = 1.0, 3.0

METRIC_KEYS = ("N", "L", "K", "K180", "rho", "C", "T", "E")


def _check_route(route):
    if len(route) == 0:
        raise ValueError("маршрут пуст")


def path_length(route):
    """L - число шагов маршрута."""
    _check_route(route)
    return len(route) - 1


def turn_counts(route):
    """Возвращает (K, K180): все смены направления и разворты на 180 градусов."""
    _check_route(route)
    steps = np.diff(np.asarray(route, dtype=int), axis=0)
    if len(steps) < 2:
        return 0, 0
    a, b = steps[:-1], steps[1:]
    k = int((a != b).any(axis=1).sum())
    k180 = int((((a + b) == 0).all(axis=1) & a.any(axis=1)).sum())
    return k, k180


def overlap_ratio(route, n_free):
    """rho = (L + 1 - N) / N."""
    _check_route(route)
    return (len(route) - n_free) / n_free


def coverage_percent(route, grid):
    """C - доля клеток поля, посещённых маршрутом, в процентах."""
    free = {(int(i), int(j)) for i, j in np.argwhere(grid == 1)}
    return len(free & {(int(i), int(j)) for i, j in route}) / len(free) * 100.0


def time_cost(length, turns, t_step=T_STEP, t_turn=T_TURN):
    """T = L * t_step + K * t_turn."""
    return length * t_step + turns * t_turn


def energy_cost(length, turns, alpha=ALPHA, beta=BETA):
    """E = alpha * L + beta * K."""
    return alpha * length + beta * turns


def route_metrics(grid, route, t_step=T_STEP, t_turn=T_TURN, alpha=ALPHA, beta=BETA):
    """Словарь метрик маршрута: N, L, K, K180, rho, C, T, E."""
    n_free = int(grid.sum())
    if n_free == 0:
        raise ValueError("на карте нет свободных клеток")
    length = path_length(route)
    k, k180 = turn_counts(route)
    return {
        "N": n_free,
        "L": length,
        "K": k,
        "K180": k180,
        "rho": overlap_ratio(route, n_free),
        "C": coverage_percent(route, grid),
        "T": time_cost(length, k, t_step, t_turn),
        "E": energy_cost(length, k, alpha, beta),
    }
