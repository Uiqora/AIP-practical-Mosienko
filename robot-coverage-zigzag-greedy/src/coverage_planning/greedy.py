"""Жадный алгоритм покрытия (этапы 3 и 5, задача 2б).

Из текущей клетки робот идёт в соседнюю непосещённую клетку; если таких
нет, кратчайшим путём (BFS по свободным клеткам) идёт к ближайшей
непосещённой клетке. Все клетки, пройденные по дороге, считаются посещёнными.

Правила разрешения ничьих (в плане - модификации G1 и G2):
  * G1 (keep_heading=False, по умолчанию): фиксированный приоритет направлений
    direction_order; среди ближайших непосещённых клеток (равное расстояние)
    выбирается минимальная по (i, j);
  * G2 (keep_heading=True): первым просматривается текущий курс (направление
    последнего шага), затем остальные направления в порядке direction_order;
    среди ближайших целей раньше берутся те, путь к которым начинается с
    текущего курса, затем минимальная по (i, j). Пока курса нет (первый шаг),
    действует порядок direction_order.

Старт при start=None - первая свободная клетка по строкам
(минимальный i, затем минимальный j), как у змейки.
"""
import numpy as np

DEFAULT_ORDER = ((-1, 0), (1, 0), (0, -1), (0, 1))  # вверх, вниз, влево, вправо


def _check_order(direction_order):
    order = tuple(tuple(int(x) for x in d) for d in direction_order)
    if sorted(order) != sorted(DEFAULT_ORDER):
        raise ValueError("direction_order должен быть перестановкой четырёх 4-соседних направлений")
    return order


def _first_step(prev, goal, cur):
    """Направление первого шага пути cur -> goal по таблице предшественников BFS."""
    x = goal
    while prev[x] != cur:
        x = prev[x]
    return (x[0] - cur[0], x[1] - cur[1])


def _path_to_nearest_unvisited(grid, cur, visited, order, heading=None):
    """Кратчайший путь (без cur, до цели включительно) к ближайшей непосещённой клетке."""
    h, w = grid.shape
    prev = {cur: None}
    level = [cur]
    while level:
        nxt_level = []
        for c in level:
            for di, dj in order:
                n = (c[0] + di, c[1] + dj)
                if 0 <= n[0] < h and 0 <= n[1] < w and grid[n] == 1 and n not in prev:
                    prev[n] = c
                    nxt_level.append(n)
        targets = [c for c in nxt_level if c not in visited]
        if targets:
            if heading is None:
                goal = min(targets)  # G1: минимальная (i, j)
            else:                    # G2: сначала цели, лежащие по текущему курсу
                goal = min(targets, key=lambda c: (_first_step(prev, c, cur) != heading, c))
            path = []
            while goal != cur:
                path.append(goal)
                goal = prev[goal]
            return path[::-1]
        level = nxt_level
    raise ValueError("остались недостижимые свободные клетки (поле несвязно)")


def greedy_route(grid, start=None, direction_order=DEFAULT_ORDER, keep_heading=False):
    """Маршрут жадного покрытия: список клеток (i, j), первая - стартовая.

    keep_heading=False - модификация G1, True - модификация G2 (см. докстринг модуля).
    """
    order = _check_order(direction_order)
    h, w = grid.shape
    free = np.argwhere(grid == 1)
    if len(free) == 0:
        raise ValueError("на карте нет свободных клеток")
    if start is None:
        start = tuple(int(x) for x in free[0])  # argwhere идёт по строкам
    else:
        start = (int(start[0]), int(start[1]))
        if not (0 <= start[0] < h and 0 <= start[1] < w) or grid[start] != 1:
            raise ValueError(f"стартовая клетка {start} не свободна")

    route = [start]
    visited = {start}
    remaining = len(free) - 1
    cur = start
    heading = None
    while remaining > 0:
        cur_order = order
        if keep_heading and heading is not None:
            cur_order = (heading,) + tuple(d for d in order if d != heading)
        step = None
        for di, dj in cur_order:
            n = (cur[0] + di, cur[1] + dj)
            if 0 <= n[0] < h and 0 <= n[1] < w and grid[n] == 1 and n not in visited:
                step = [n]
                break
        if step is None:
            step = _path_to_nearest_unvisited(
                grid, cur, visited, cur_order, heading if keep_heading else None)
        for c in step:
            route.append(c)
            if c not in visited:
                visited.add(c)
                remaining -= 1
        cur = route[-1]
        heading = (cur[0] - route[-2][0], cur[1] - route[-2][1])
    return route
