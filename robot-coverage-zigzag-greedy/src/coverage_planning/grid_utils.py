"""Утилиты сетки и маршрута (этап 2).

Маршрут - список клеток (i, j); соседние клетки маршрута 4-соседние.
"""
from collections import deque
import numpy as np

NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def bfs_path(grid, start, goal):
    """Кратчайший путь по свободным клеткам (4-связность).

    Возвращает клетки от следующей за start до goal включительно.
    """
    if start == goal:
        return []
    h, w = grid.shape
    prev = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for di, dj in NEIGHBORS:
            nxt = (cur[0] + di, cur[1] + dj)
            if 0 <= nxt[0] < h and 0 <= nxt[1] < w and grid[nxt] == 1 and nxt not in prev:
                prev[nxt] = cur
                if nxt == goal:
                    path = []
                    while nxt != start:
                        path.append(nxt)
                        nxt = prev[nxt]
                    return path[::-1]
                queue.append(nxt)
    raise ValueError(f"клетка {goal} недостижима из {start}")


def validate_route(grid, route):
    """True, если маршрут идёт по свободным клеткам 4-соседними шагами и покрывает всё поле."""
    if not route:
        return False
    h, w = grid.shape
    for (i, j) in route:
        if not (0 <= i < h and 0 <= j < w) or grid[i, j] != 1:
            return False
    for a, b in zip(route, route[1:]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            return False
    return len(set(route)) == int(grid.sum())


def revisit_count(route):
    """Число повторных заходов в уже пройденные клетки."""
    return len(route) - len(set(route))
