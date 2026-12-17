"""Зигзагообразный (змейка) алгоритм покрытия (задача 2а)."""
import numpy as np
from .grid_utils import bfs_path


def _targets(grid):
    """Клетки в порядке змейки по строкам: направление чередуется от строки к строке."""
    out, k = [], 0
    for i, row in enumerate(grid):
        js = np.flatnonzero(row)
        if js.size == 0:
            continue
        if k % 2:
            js = js[::-1]
        out.extend((i, int(j)) for j in js)
        k += 1
    return out


def zigzag_route(grid, orient="rows", start=None):
    """Маршрут змейки.

    orient="rows" - проходы вдоль строк, "cols" - вдоль столбцов.
    Если следующая цель не соседняя (разрыв строки, смена ширины),
    переход идёт кратчайшим путём по свободным клеткам. Клетки, уже
    пройденные по дороге, повторно целями не становятся.

    start - стартовая клетка. Карта зеркалится (по вертикали, по горизонтали
    или по обеим осям) так, чтобы start стала первой клеткой змейки; тогда
    змейка идёт от start без лишнего перехода (угловые старты). Если
    зеркалирование не помогло (например, случайная клетка внутри поля),
    робот сначала идёт кратчайшим путём (BFS) в первую клетку змейки, и этот
    переход входит в маршрут. start=None - прежнее поведение.
    """
    if orient == "cols":
        st = None if start is None else (start[1], start[0])
        return [(j, i) for i, j in zigzag_route(grid.T, "rows", st)]
    if orient != "rows":
        raise ValueError("orient должен быть 'rows' или 'cols'")
    if start is not None:
        start = (int(start[0]), int(start[1]))
        H, W = grid.shape
        for fu in (False, True):
            for fl in (False, True):
                g = grid[::-1] if fu else grid
                g = g[:, ::-1] if fl else g
                s = (H - 1 - start[0] if fu else start[0],
                     W - 1 - start[1] if fl else start[1])
                if _targets(g)[0] == s:
                    r = zigzag_route(g, "rows")
                    return [(H - 1 - i if fu else i, W - 1 - j if fl else j) for i, j in r]
        base = zigzag_route(grid, "rows")
        return [start] + bfs_path(grid, start, base[0]) + base[1:] if start != base[0] else base
    targets = _targets(grid)
    if not targets:
        raise ValueError("пустая карта")
    route = [targets[0]]
    seen = {targets[0]}
    for t in targets[1:]:
        if t in seen:
            continue
        cur = route[-1]
        if abs(cur[0] - t[0]) + abs(cur[1] - t[1]) == 1:
            path = [t]
        else:
            path = bfs_path(grid, cur, t)
        route.extend(path)
        seen.update(path)
    return route


def zigzag_best(grid):
    """Лучшая из двух ориентаций по длине маршрута: (маршрут, orient)."""
    rows = zigzag_route(grid, "rows")
    cols = zigzag_route(grid, "cols")
    return (cols, "cols") if len(cols) < len(rows) else (rows, "rows")
