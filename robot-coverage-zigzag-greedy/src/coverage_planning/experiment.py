"""Вычислительный эксперимент (этап 5, задача 3).

Факторы (п. 2.7 плана): карта x масштаб x алгоритм x стартовая клетка.
Алгоритмы: змейка по строкам, змейка по столбцам, жадный G1, жадный G2.
Старты: углы поля (для каждого угла сетки - ближайшая свободная клетка, дубликаты
отбрасываются) и n_random случайных свободных клеток; случайные старты
воспроизводимы (seed, код карты и масштаб задают генератор), а набор стартов
одинаков для всех алгоритмов на данной карте и масштабе (нужно для парных тестов).

Старт змейки: если zigzag_route принимает параметр start, он передаётся ей;
иначе робот сначала идёт кратчайшим путём (BFS) в стартовую клетку змейки
(первая клетка маршрута zigzag_route), а затем выполняет змейку. Переход
учитывается в метриках. Режим записывается в протокол запуска.

Результат: CSV со столбцами COLUMNS (формат из п. 3.4 плана плюс rows_multi,
cols_multi, start_kind, нужные для этапа 6). Каждый маршрут проверяется:
validate_route и C = 100, иначе RuntimeError.
"""
import csv
import inspect
import json
import time
from pathlib import Path

import numpy as np

from coverage_planning.maps import MAP_CODES, make_map, shape_stats
from coverage_planning.grid_utils import bfs_path, validate_route
from coverage_planning.zigzag import zigzag_route
from coverage_planning.greedy import greedy_route
from coverage_planning.metrics import route_metrics

SCALES = (20, 40, 80)
ALGORITHMS = ("zigzag_rows", "zigzag_cols", "greedy_g1", "greedy_g2")
ORIENTATION = {"zigzag_rows": "rows", "zigzag_cols": "cols", "greedy_g1": "", "greedy_g2": ""}
N_RANDOM = 20
SEED = 20260101

COLUMNS = ("map", "scale", "algorithm", "orientation", "start", "N", "V", "segments",
           "L", "K", "K180", "rho", "C", "T", "E", "rows_multi", "cols_multi", "start_kind")


def corner_starts(grid):
    """Ближайшие к четырём углам сетки свободные клетки (дубликаты отбрасываются)."""
    h, w = grid.shape
    free = np.argwhere(grid == 1)
    res = []
    for ci, cj in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)):
        d = (free[:, 0] - ci) ** 2 + (free[:, 1] - cj) ** 2
        k = int(np.lexsort((free[:, 1], free[:, 0], d))[0])  # по d, затем i, затем j
        cell = (int(free[k, 0]), int(free[k, 1]))
        if cell not in res:
            res.append(cell)
    return res


def pick_starts(grid, code, n, seed=SEED, n_random=N_RANDOM):
    """Список (клетка, вид) : сначала углы ("corner"), затем случайные ("random")."""
    corners = corner_starts(grid)
    rest = [(int(i), int(j)) for i, j in np.argwhere(grid == 1) if (int(i), int(j)) not in corners]
    rng = np.random.default_rng([seed, MAP_CODES.index(code), n])
    idx = sorted(rng.choice(len(rest), size=min(n_random, len(rest)), replace=False))
    return [(c, "corner") for c in corners] + [(rest[k], "random") for k in idx]


def zigzag_start_mode():
    """'native', если zigzag_route сам принимает start, иначе 'prefix'."""
    return "native" if "start" in inspect.signature(zigzag_route).parameters else "prefix"


def zigzag_from_start(grid, orient, start):
    """Змейка, начинающаяся в клетке start (см. докстринг модуля)."""
    if zigzag_start_mode() == "native":
        return zigzag_route(grid, orient, start=start)
    base = zigzag_route(grid, orient)
    return [start] + bfs_path(grid, start, base[0]) + base[1:]


def build_route(algorithm, grid, start):
    """Маршрут выбранного алгоритма из клетки start."""
    if algorithm in ("zigzag_rows", "zigzag_cols"):
        return zigzag_from_start(grid, ORIENTATION[algorithm], start)
    if algorithm == "greedy_g1":
        return greedy_route(grid, start=start)
    if algorithm == "greedy_g2":
        return greedy_route(grid, start=start, keep_heading=True)
    raise ValueError(f"неизвестный алгоритм: {algorithm}")


def run_experiment(map_codes=MAP_CODES, scales=SCALES, algorithms=ALGORITHMS,
                   seed=SEED, n_random=N_RANDOM, t_step=1.0, t_turn=2.0,
                   alpha=1.0, beta=3.0, log=None):
    """Серия запусков; возвращает список словарей со столбцами COLUMNS."""
    rows = []
    for code in map_codes:
        for n in scales:
            grid = make_map(code, n)
            st = shape_stats(grid)
            starts = pick_starts(grid, code, n, seed, n_random)
            for algorithm in algorithms:
                seg = st["col_segments"] if algorithm == "zigzag_cols" else st["row_segments"]
                for cell, kind in starts:
                    route = build_route(algorithm, grid, cell)
                    m = route_metrics(grid, route, t_step, t_turn, alpha, beta)
                    if not validate_route(grid, route) or m["C"] != 100:
                        raise RuntimeError(f"некорректный маршрут: {code} n={n} {algorithm} старт={cell}")
                    rows.append({
                        "map": code, "scale": n, "algorithm": algorithm,
                        "orientation": ORIENTATION[algorithm], "start": f"{cell[0]}_{cell[1]}",
                        "N": m["N"], "V": st["V"], "segments": seg,
                        "L": m["L"], "K": m["K"], "K180": m["K180"], "rho": m["rho"],
                        "C": m["C"], "T": m["T"], "E": m["E"],
                        "rows_multi": st["rows_multi"], "cols_multi": st["cols_multi"],
                        "start_kind": kind})
            if log:
                log(f"{code} n={n}: {len(starts)} стартов x {len(algorithms)} алгоритмов")
    return rows


def save_csv(rows, path):
    """Записать результаты в CSV (папки создаются)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def load_csv(path):
    """Прочитать CSV эксперимента; числовые столбцы приводятся к int/float."""
    ints = ("scale", "N", "segments", "L", "K", "K180", "rows_multi", "cols_multi")
    floats = ("V", "rho", "C", "T", "E")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ints:
            r[k] = int(r[k])
        for k in floats:
            r[k] = float(r[k])
    return rows


def save_protocol(path, params, n_rows, seconds):
    """Протокол запуска: параметры, число строк, время, режим старта змейки."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    info = dict(params, n_rows=n_rows, seconds=round(seconds, 1),
                zigzag_start_mode=zigzag_start_mode(), columns=list(COLUMNS))
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def timed_run(**kwargs):
    """run_experiment с замером времени: возвращает (rows, seconds)."""
    t0 = time.time()
    rows = run_experiment(**kwargs)
    return rows, time.time() - t0
